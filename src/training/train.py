"""Train ONE segmentation model, then export it for the Chisel server.

    python -m src.training.train [hydra overrides]        e.g.  data=oem_road loss=road train.epochs=2

What a run does, in order (each step is a numbered block in main() at the bottom of this file):
  1. Build the final config: Hydra's config, then offline mode, then the settings a ClearML clone changed.
  2. Find the data and record exactly which files and which code this run uses.
  3. Build the data loaders, the model and the Lightning trainer.
  4. Train (or continue a stopped run), then reload the epoch with the best val/iou.
  5. Choose the threshold, then export the ONNX files the server loads.
  6. Write metadata.json and upload everything to ClearML.

Words used below:
  info file    road.onnx.json, the small file next to road.onnx; the server reads the threshold from it
  shrunk       the same ONNX with its weights stored as int8 (about 4x smaller): the file production gets
  TTA          test-time augmentation: average the model over flipped / rotated copies (the server does none)
  provenance   where a result came from: commit, packages, data hashes, task id

Files land in the Hydra output folder (outputs/<date>/<time>/); ClearML also keeps best.ckpt as an output Model.
Facts the config cannot tell (data hashes, tile counts, device, file hashes) go to Hyperparameters -> Run; the final
config goes to Hyperparameters -> Resolved. Both are display only: edit "Overrides" to change a run.
Register the base task with NO extra arguments, because they are baked into every clone (docs/GUIDE.md).
Exit code 2 = a gate failed.
"""
from __future__ import annotations

import json
from pathlib import Path

import hydra
import lightning as L
import torch
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from ..common import offline
from ..common.clearml_utils import Reporter, flatten, init_clearml
from ..common.envinfo import git_state
from ..data.tiles import TileDataset, class_names, resolve_root
from ..export_onnx import export_model, shrink_and_record, threshold_from_rows, validate_onnx
from ..gates.preflight import gate_preflight
from .logger import ClearMLLogger
from .metadata import data_fingerprint, sha256_state, write_metadata
from .module import SegModule
from .sweep import report_sweep, run_sweep

REMOTE_PREFIXES = ("http://", "https://", "s3://", "gs://")    # a path starting like this is downloaded first
DEFAULT_THRESHOLD = 0.5                                       # used to score the ONNX files when no sweep ran


# ---------------------------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------------------------

def local_path(path_or_url):
    """A file on this machine for `path_or_url`.

    A URL (the ClearML files server, S3, GCS) is downloaded into the ClearML cache with this machine's credentials.
    A local path is returned unchanged."""
    if str(path_or_url).startswith(REMOTE_PREFIXES):
        from clearml import StorageManager

        return StorageManager.get_local_copy(str(path_or_url))
    return path_or_url


def upload(task, **artifacts):
    """Attach each file to the ClearML task: upload(task, metadata=path) -> artifact "metadata".
    Does nothing when ClearML is off (task is None)."""
    if task:
        for name, path in artifacts.items():
            task.upload_artifact(name, artifact_object=str(path))


def param_count(module, trainable_only: bool = False) -> int:
    """Number of weights in the model (only the ones that will be trained, if asked)."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


def warn_if_data_not_pinned(cfg, root: Path) -> None:
    """A ClearML run that reads a local folder cannot be repeated on another machine: say so."""
    if cfg.clearml.enabled and not offline.mode() and not cfg.data.get("clearml_dataset_id"):
        print(f"[reproducibility] WARNING: data.clearml_dataset_id is null, so this run reads the local folder {root} "
              "and a ClearML clone on another machine will not get the same data. "
              "Pass data.clearml_dataset_id=<id>.", flush=True)


def read_split(root: Path) -> dict | None:
    """<root>/split.json: how the dataset was split (written by src/data/prepare_oem.py). None for older datasets."""
    path = root / "split.json"
    return json.loads(path.read_text()) if path.exists() else None


def write_run_config(cfg, provenance: dict, folder: Path) -> Path:
    """run_config/{config.yaml, provenance.json}: the config this run REALLY used and where it came from.

    It is written after the ClearML Overrides (the Hydra copy in .hydra/ is from before them), so it is the one to
    trust. Download the artifact, unzip, and run it anywhere:
        python -m src.training.train --config-dir <folder> --config-name config"""
    folder.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, folder / "config.yaml", resolve=True)
    (folder / "provenance.json").write_text(json.dumps(provenance, indent=2))
    return folder


# ---------------------------------------------------------------------------------------------------------------------
# Starting weights: train.init_from and train.freeze_encoder
# ---------------------------------------------------------------------------------------------------------------------

def load_starting_weights(module, cfg) -> None:
    """train.init_from: copy weights from a trained checkpoint into this fresh model.

    train.init_part chooses how much: "encoder" (the default) or "all" (the whole network). The run then starts
    fresh (epoch 0, new optimizer); to CONTINUE a run use train.resume_from instead. Fails loudly when the
    checkpoint does not fit this model, so a wrong architecture is never silently half-loaded."""
    source = cfg.train.get("init_from")
    if not source:
        return
    source = local_path(source)
    checkpoint_weights = torch.load(source, map_location="cpu", weights_only=False)["state_dict"]

    # In a Lightning checkpoint the network's weights are named "model.<...>", the encoder's "model.encoder.<...>".
    part_name = cfg.train.get("init_part", "encoder")
    whole_network = part_name != "encoder"
    prefix = "model." if whole_network else "model.encoder."
    target = module.model if whole_network else module.model.encoder
    weights = {name[len(prefix):]: w for name, w in checkpoint_weights.items() if name.startswith(prefix)}

    # Compare the names ourselves: smp's encoder load_state_dict does not report what it skipped.
    expected = set(target.state_dict())
    missing, unexpected = expected - set(weights), set(weights) - expected
    target.load_state_dict(weights, strict=False)
    print(f"[init] loaded {len(weights)} tensors ({part_name}) from {source}; "
          f"missing {len(missing)}, unexpected {len(unexpected)}", flush=True)

    # ResNet encoders in smp drop their unused classifier ("fc.*"), so those names are allowed to be left over.
    really_unexpected = {name for name in unexpected if not name.startswith("fc.")}
    if not weights or missing or really_unexpected:
        raise RuntimeError(f"init_from does not match this model (wrong architecture or encoder?): "
                           f"{len(missing)} missing, {len(really_unexpected)} unexpected tensors")


def freeze_encoder_if_asked(module, cfg) -> None:
    """train.freeze_encoder: the encoder's weights stop learning; only the decoder trains.
    (SegModule unfreezes it again at train.unfreeze_at_epoch, if that is set.)"""
    if not cfg.train.get("freeze_encoder"):
        return
    for p in module.model.encoder.parameters():
        p.requires_grad = False
    trainable, total = param_count(module, trainable_only=True), param_count(module)
    print(f"[freeze] encoder frozen: {trainable / 1e6:.2f} M of {total / 1e6:.2f} M parameters will train",
          flush=True)


def apply_init_and_freeze(module, cfg) -> None:
    """Both of the above, in this order. Each prints what it did, so the log shows what a run really started from."""
    load_starting_weights(module, cfg)
    freeze_encoder_if_asked(module, cfg)


# ---------------------------------------------------------------------------------------------------------------------
# Data loaders, trainer, and the record of the run
# ---------------------------------------------------------------------------------------------------------------------

def make_loaders(cfg, root: Path, device: str) -> tuple[DataLoader, DataLoader]:
    """Train loader (augmented, shuffled, last incomplete batch dropped) and val loader (as is)."""
    loader_args = dict(batch_size=cfg.train.batch_size, num_workers=cfg.train.num_workers,
                       pin_memory=device == "cuda")
    train_tiles = TileDataset(root, cfg.data.splits.train, cfg, augment=True)
    val_tiles = TileDataset(root, cfg.data.splits.val, cfg)
    train_loader = DataLoader(train_tiles, shuffle=True, drop_last=True, **loader_args)
    val_loader = DataLoader(val_tiles, **loader_args)
    return train_loader, val_loader


def build_trainer(cfg, task, out_dir: Path, device: str):
    """The Lightning Trainer. It keeps ONE checkpoint, the epoch with the best val/iou, and stops early after
    train.patience epochs without a new best. Mixed precision (faster, less memory) only on an NVIDIA GPU.
    Returns (trainer, checkpoint_keeper, precision)."""
    precision = "16-mixed" if cfg.train.amp and device == "cuda" else 32
    checkpoint_keeper = ModelCheckpoint(dirpath=out_dir / "checkpoints", filename="best",
                                        monitor="val/iou", mode="max", save_top_k=1)
    early_stop = EarlyStopping("val/iou", mode="max", patience=cfg.train.patience)
    trainer = L.Trainer(max_epochs=cfg.train.epochs, accelerator="auto", devices=1, precision=precision,
                        deterministic="warn" if cfg.train.deterministic else None,
                        logger=ClearMLLogger(task, class_names(cfg.data)) if task else False,
                        callbacks=[checkpoint_keeper, early_stop],
                        default_root_dir=out_dir, enable_progress_bar=False, num_sanity_val_steps=0)
    return trainer, checkpoint_keeper, precision


def describe_run(cfg, data: dict, split: dict | None, train_loader, module, trainer, precision) -> dict:
    """The facts of this run that the config cannot tell, in one flat dict (the [run] line of the log).

    Tile counts and hashes per split, how the split was made, model size, a hash of the starting weights, and the
    device. Shown in ClearML under Hyperparameters -> Run, so two runs can be compared side by side."""
    run = {f"{split_name}_tiles": info["tiles"] for split_name, info in data.items()}
    run.update({f"{split_name}_sha256": info["sha256"] for split_name, info in data.items()})
    if split:
        run.update({f"split.{key}": value for key, value in flatten(split).items()})
    else:
        run["split"] = "not recorded (dataset made before split.json); see the per-split sha256"
    run.update({
        "steps_per_epoch": len(train_loader),
        "model_params": param_count(module),
        "encoder_init_sha256": sha256_state(module.model.encoder.state_dict()),     # the pretrained starting point
        "model_init_sha256": sha256_state(module.model.state_dict()),
        "scheduler": f"CosineAnnealingLR(T_max={cfg.train.epochs})",
        "device": str(trainer.strategy.root_device),
        "precision": str(precision),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    })
    return run


# ---------------------------------------------------------------------------------------------------------------------
# After training: threshold sweep and export for the Chisel server
# ---------------------------------------------------------------------------------------------------------------------

def sweep_thresholds(cfg, module, root: Path, device: str, reporter):
    """Score the trained model on the sweep split for every TTA set x threshold (src/training/sweep.py).
    Returns (sweep_table, best_row), or (None, None) when sweep.enabled is false."""
    if not cfg.sweep.enabled:
        return None, None
    sweep_tiles = TileDataset(root, cfg.data.splits[cfg.sweep.split], cfg)
    sweep_loader = DataLoader(sweep_tiles, batch_size=cfg.train.batch_size, num_workers=cfg.train.num_workers)
    sweep_table, best_row = run_sweep(module, sweep_loader, cfg, device)
    report_sweep(reporter, sweep_table, best_row, cfg.sweep.metric)
    return sweep_table, best_row


def export_for_server(cfg, task, reporter, module, sweep_table, root: Path, out_dir: Path) -> dict:
    """Write the files the Chisel server loads, and check them the way the server runs them.

      onnx/<class>.onnx          the model: RGB/255 in, sigmoid probabilities out, 1280 x 1280
      onnx/shrunk/<class>.onnx   the same with int8 weights: the file production gets
      onnx/<class>.onnx.json     the info file: classes, threshold, sha256 of both files, task id, commit, scores
    Returns the info file's "files" block."""
    export_cfg, names = cfg.export.onnx, class_names(cfg.data)
    one_class = len(names) == 1

    # The threshold the server will use: the best sweep row WITHOUT TTA, because the server does no TTA.
    threshold = None
    if sweep_table is not None and one_class:
        threshold = threshold_from_rows(sweep_table.to_dict("records"), cfg.sweep.metric, names[0])

    onnx_path = out_dir / "onnx" / f"{names[0] if one_class else 'model'}.onnx"
    export_model(module.model, onnx_path, names, export_cfg.size, threshold=threshold,
                 architecture=f"{cfg.model.arch}/{cfg.model.encoder_name}")

    # Shrink to int8, and write into the info file where the files came from (so production can be traced back).
    git = git_state()
    source = {"task_id": task.id if task else None,
              "task_url": task.get_output_log_web_page() if task else None,
              "commit": git["commit"],
              "uncommitted_changes": any(not line.startswith("??") for line in git["status"])}
    files = shrink_and_record(onnx_path, export_cfg.shrink, source)
    info_path = onnx_path.with_suffix(".onnx.json")
    info = json.loads(info_path.read_text())
    reporter.params("Run", {f"{name}_sha256": entry["sha256"] for name, entry in info["files"].items()})

    # Score both files through the server's own pre/post-processing. The server only divides by 255, so a model
    # trained with mean/std normalisation cannot be scored this way.
    if export_cfg.validate.enabled and one_class and cfg.data.mean is None:
        check_tiles = TileDataset(root, cfg.data.splits[cfg.sweep.split], cfg,
                                  limit=export_cfg.validate.tiles, seed=cfg.seed)
        score_threshold = threshold if threshold is not None else DEFAULT_THRESHOLD
        scores = validate_onnx(files, check_tiles, score_threshold, export_cfg.size,
                               scale=export_cfg.validate.get("scale", "native"))
        if "onnx_shrunk_iou" in scores:
            scores["onnx_shrunk_iou_drop"] = scores["onnx_iou"] - scores["onnx_shrunk_iou"]
        for name, value in scores.items():
            reporter.single(name, value)
        print(f"[export] server-path scores on {len(check_tiles)} {cfg.sweep.split} tiles: {scores}", flush=True)
        info["server_path_iou"] = {"tiles": len(check_tiles), **scores}
        info_path.write_text(json.dumps(info, indent=2))

    upload(task, **files, onnx_meta=info_path)
    return info["files"]


# ---------------------------------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------------------------------

@hydra.main(config_path="../../conf", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    out_dir = Path(HydraConfig.get().runtime.output_dir)

    # 1. The final config: Hydra's (cfg), then CHISEL_OFFLINE, then what a ClearML clone changed in "Overrides".
    cfg = offline.apply(cfg)
    task, cfg = init_clearml(cfg)                      # task is None when ClearML is off
    reporter = Reporter(task)
    L.seed_everything(cfg.seed, workers=True)
    OmegaConf.save(cfg, out_dir / "resolved_config.yaml", resolve=True)

    # 2. The data, and a record of exactly which files and which code this run uses.
    root = resolve_root(cfg)                           # the ClearML Dataset (downloaded) or data.root
    warn_if_data_not_pinned(cfg, root)
    data = data_fingerprint(root, cfg.data.splits.values())          # tile count + sha256 per split
    provenance = offline.provenance(git_state(), data, task.id if task else None)
    # started from a downloaded run_config? then check it is the same code and data
    offline.check_provenance(offline.config_dirs(HydraConfig.get()), provenance)
    run_config = write_run_config(cfg, provenance, out_dir / "run_config")
    upload(task, resolved_config=out_dir / "resolved_config.yaml", hydra_snapshot=out_dir / ".hydra",
           run_config=run_config)
    preflight = gate_preflight(cfg, task, reporter, root, out_dir) if cfg.preflight.enabled else {}
    split = read_split(root)

    # 3. Data loaders, model and trainer.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader = make_loaders(cfg, root, device)
    module = SegModule(cfg)                            # the network + loss + metrics (src/training/module.py)
    apply_init_and_freeze(module, cfg)
    trainer, checkpoint_keeper, precision = build_trainer(cfg, task, out_dir, device)
    run = describe_run(cfg, data, split, train_loader, module, trainer, precision)
    reporter.params("Run", run)
    print(f"[run] {json.dumps(run)}", flush=True)

    # 4. Train (or continue a stopped run from its checkpoint), then reload the best epoch.
    resume = cfg.train.get("resume_from")
    if resume:
        resume = local_path(resume)
        print(f"[resume] continuing from {resume}", flush=True)
    trainer.fit(module, train_loader, val_loader, ckpt_path=str(resume) if resume else None)
    best_checkpoint = checkpoint_keeper.best_model_path
    module.load_state_dict(torch.load(best_checkpoint, map_location="cpu", weights_only=False)["state_dict"])
    reporter.single("best_val_iou", module.best_iou)

    # 5. Choose the threshold, then export the ONNX files for the server.
    sweep_table, best_row = sweep_thresholds(cfg, module, root, device, reporter)
    onnx_files = {}
    if cfg.export.onnx.enabled:
        onnx_files = export_for_server(cfg, task, reporter, module, sweep_table, root, out_dir)

    # 6. metadata.json and the last artifacts. They need the sweep; without it only the ClearML Model is kept.
    if sweep_table is not None:
        meta_path = out_dir / cfg.finalize.metadata_file
        write_metadata(meta_path, cfg, task, best_checkpoint, module, preflight, sweep_table, best_row,
                       run=run, data=data, split=split, onnx=onnx_files)
        upload(task, best_checkpoint=best_checkpoint, metadata=meta_path)

    # Pipeline steps have been seen to end as "completed" rather than "published"; cause not investigated.
    if task and cfg.finalize.publish_on_completion:
        task.publish_on_completion(True)


if __name__ == "__main__":
    main()
