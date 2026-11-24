"""Export a trained model to ONNX in the form the Chisel server loads, and check it against PyTorch.

  # from a finished training run (best.ckpt + metadata.json are artifacts of the train Task)
  python -m src.export_onnx --checkpoint best.ckpt --metadata metadata.json --out models/vegetation.onnx
  # untrained model, only to test sizes / speed / the serving path
  python -m src.export_onnx --random --data vegetation --architecture unet --encoder resnet34 \
      --out models/vegetation.onnx

Contract of the exported file (matches libs/preprocess.py of the server):
  input   "images"  float32 (1, 3, S, S)   RGB scaled to 0..1 (no mean/std), letterboxed to S x S, pad value 114
  output  "probs"   float32 (1, C, S, S)   sigmoid probabilities, C = number of classes (1 per production model)
  S = --size, default 1280 (the server's input size)
A sidecar <out>.json carries the class name(s) and the threshold the server should use (best at TTA "none",
because the server does no test-time augmentation). The server needs the matching post-processing:
serving/postprocess_semantic.py.
After training, src.training.train also shrinks the file (shrunk/<class>.onnx, the one for production), writes the
train Task id, git commit and the sha256 of both files into the sidecar, and checks both through the server's
pre/post-processing (validate_onnx).

Words used below:
  ONNX         a file format for a trained network that runs without PyTorch (the server uses onnxruntime)
  parity       the ONNX file gives the same output as the PyTorch model, within PARITY_TOLERANCE
  letterbox    resize an image to fit S x S keeping its shape, and fill the rest with grey (114): the server's rule
               for an image of S px or less
  native       how the server sees a piece of a LARGE image: at its own scale, the rest of the tile filled with 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from .model_factory import build_model

SERVER_INPUT_SIZE = 1280                     # the Chisel server's INPUT_SIZE / SLICE_SIZE
DEFAULT_OPSET = 17                           # ONNX operator set version
PARITY_TOLERANCE = 1e-3                      # largest allowed |torch - onnx| difference on a random input
LETTERBOX_PAD = 114                          # the grey the server pads letterboxed images with
EPS = 1e-8


# ---------------------------------------------------------------------------------------------------------------------
# Config and threshold
# ---------------------------------------------------------------------------------------------------------------------

def load_cfg(a):
    """The config to build the network from: the one stored in metadata.json, or composed from --data etc."""
    if a.metadata:
        return OmegaConf.create(json.loads(Path(a.metadata).read_text())["config"])
    return compose_config([f"data={a.data}", f"architecture={a.architecture}", f"encoder={a.encoder}"])


def compose_config(overrides: list[str]):
    """Hydra config from the repo's conf/, inside or outside a running Hydra app."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    if GlobalHydra.instance().is_initialized():
        return compose("config", overrides=overrides)
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / "conf"), version_base="1.3"):
        return compose("config", overrides=overrides)


def threshold_from_rows(rows: list[dict], metric: str, class_name: str) -> float | None:
    """Best threshold among the sweep rows with tta == "none" (the server runs no TTA).
    Uses the class's own column (iou_road) when there is one, else the mean (iou). A tie goes to the lower threshold."""
    rows = [r for r in rows if r["tta"] == "none"]
    if not rows:
        return None
    key = f"{metric}_{class_name}" if f"{metric}_{class_name}" in rows[0] else metric
    return float(max(rows, key=lambda r: r[key])["threshold"])


def best_threshold_without_tta(metadata_path: str | None, class_name: str) -> float | None:
    """threshold_from_rows on the sweep stored in a run's metadata.json (None without a metadata file)."""
    if not metadata_path:
        return None
    meta = json.loads(Path(metadata_path).read_text())
    return threshold_from_rows(meta["sweep"]["results"], meta["config"]["sweep"]["metric"], class_name)


# ---------------------------------------------------------------------------------------------------------------------
# Writing the files
# ---------------------------------------------------------------------------------------------------------------------

def export_model(network: torch.nn.Module, out: Path, names: list[str], size: int = SERVER_INPUT_SIZE,
                 opset: int = DEFAULT_OPSET, threshold: float | None = None, architecture: str = "") -> dict:
    """Wrap `network` (logits) with a sigmoid, export to ONNX, check onnxruntime == PyTorch, write the sidecar json."""
    import onnxruntime as ort

    model = torch.nn.Sequential(network.cpu().eval(), torch.nn.Sigmoid()).eval()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.rand(1, 3, size, size)
    torch.onnx.export(model, dummy, str(out), input_names=["images"], output_names=["probs"],
                      opset_version=opset, dynamo=False)

    # parity: the same random input through onnxruntime and through PyTorch
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        expected = model(dummy).numpy()
    got = session.run(["probs"], {"images": dummy.numpy()})[0]
    diff = float(np.abs(expected - got).max())
    print(f"[export] {out.name} ({out.stat().st_size / 1e6:.1f} MB) output {got.shape} max |torch - onnx| = {diff:.2e}")
    if diff > PARITY_TOLERANCE:
        raise RuntimeError(f"ONNX parity failed: {diff}")

    sidecar = {"classes": names, "input_size": size, "input": "RGB float32 0..1 letterboxed, pad 114",
               "output": "sigmoid probabilities (1, C, S, S)", "tta": "none", "threshold": threshold,
               "architecture": architecture, "opset": opset}
    out.with_suffix(".onnx.json").write_text(json.dumps(sidecar, indent=2))
    return sidecar


def shrink_and_record(onnx_path: Path, shrink, source: dict) -> dict[str, Path]:
    """Shrink `onnx_path` (if enabled) to shrunk/<same name>, then add `source` (task, commit) and the sha256 and size
    of every file to the sidecar, so a file in production can be traced to its run. Returns {artifact name: path}."""
    from .shrink import shrink_onnx_weights
    from .training.metadata import sha256_file

    files = {"onnx": onnx_path}
    if shrink.enabled:
        files["onnx_shrunk"] = onnx_path.parent / "shrunk" / onnx_path.name
        shrink_onnx_weights(str(onnx_path), str(files["onnx_shrunk"]), method=shrink.method,
                            ir_version=shrink.ir_version)
    sidecar_path = onnx_path.with_suffix(".onnx.json")
    sidecar = json.loads(sidecar_path.read_text())
    sidecar["source"] = source
    sidecar["files"] = {name: {"file": str(path.relative_to(onnx_path.parent)), "sha256": sha256_file(path),
                               "bytes": path.stat().st_size}
                        for name, path in files.items()}
    sidecar_path.write_text(json.dumps(sidecar, indent=2))
    return files


# ---------------------------------------------------------------------------------------------------------------------
# Scoring the files the way the server runs them
# ---------------------------------------------------------------------------------------------------------------------

def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    """The server's libs/preprocess.letterbox (auto=False): fit into size x size, pad 114 on both sides.
    Returns (padded image, scale ratio, (horizontal pad, vertical pad) per side)."""
    import cv2

    h, w = img.shape[:2]
    ratio = min(size / h, size / w)
    new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
    pad_w, pad_h = (size - new_w) / 2, (size - new_h) / 2
    if (new_w, new_h) != (w, h):
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    # the 0.1 rounds an odd total padding the same way as the server
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    grey = (LETTERBOX_PAD, LETTERBOX_PAD, LETTERBOX_PAD)
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=grey), ratio, (pad_w, pad_h)


def to_native_tile(img: np.ndarray, size: int) -> np.ndarray:
    """A tile as the server's slicing sees a piece of a LARGE image (> 1280 px): at its own scale in the top left of a
    size x size tile, padded with 0 (libs/slice_inference.py, pad_edges). No resize, so the model sees real pixels."""
    h, w = img.shape[:2]
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[:min(h, size), :min(w, size)] = img[:size, :size]
    return canvas


def _as_model_input(img: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 -> (1, 3, H, W) float32 in 0..1, as the server feeds onnxruntime."""
    return np.ascontiguousarray(img.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)


def validate_onnx(files: dict[str, Path], ds, threshold: float, size: int, scale: str = "native") -> dict[str, float]:
    """IoU, precision, recall and F1 of each single-class ONNX file on `ds`, through the server's path:
    uint8 tile -> RGB/255 -> onnxruntime CPU -> 0/255 mask. Same tiles and threshold for every file. `scale` is how the server treats the tile:
      native     as a piece of a large image (97% of Chisel crops are > 1280 px): its own scale, padded with 0
      letterbox  as a small image (<= 1280 px): letterboxed up to size x size. A 416 px crop is enlarged 3x, so
                 objects are 3x bigger than in training: this scores far lower and says little about large images
      both       native as `<file>_iou`, letterbox as `<file>_iou_letterbox`
    With one scale its numbers are plain `<file>_iou`, `<file>_precision`, `<file>_recall`, `<file>_f1`."""
    import onnxruntime as ort

    from serving.postprocess_semantic import postprocess_semantic_masks

    modes = ("native", "letterbox") if scale == "both" else (scale,)
    sessions = {name: ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
                for name, path in files.items()}
    counts = {(name, mode): np.zeros(3) for name in files for mode in modes}              # tp, fp, fn
    for i in range(len(ds)):
        img = np.rint(ds.image(i).transpose(1, 2, 0) * 255).astype(np.uint8)    # back to the tile the server receives
        truth = ds.mask(i)[0] > 0.5
        for mode in modes:
            as_native = mode == "native" and max(img.shape[:2]) <= size
            if as_native:
                x = _as_model_input(to_native_tile(img, size))
            else:                                      # letterbox (also: a tile bigger than size)
                padded, ratio, pad = letterbox(img, size)
                x = _as_model_input(padded)
            for name, session in sessions.items():
                probs = session.run(["probs"], {"images": x})
                if as_native:
                    pred = probs[0][0, 0][:img.shape[0], :img.shape[1]] > threshold
                else:
                    pred = postprocess_semantic_masks(probs, img.shape[:2], ratio, pad, size, threshold) > 0
                counts[name, mode] += [(pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth).sum()]

    scores = {}
    for (name, mode), (tp, fp, fn) in counts.items():
        suffix = "" if mode == modes[0] else f"_{mode}"
        scores |= {f"{name}_iou{suffix}": float(tp / (tp + fp + fn + EPS)),
                   f"{name}_precision{suffix}": float(tp / (tp + fp + EPS)),   # of what it marks, how much is right
                   f"{name}_recall{suffix}": float(tp / (tp + fn + EPS)),      # of what is there, how much it finds
                   f"{name}_f1{suffix}": float(2 * tp / (2 * tp + fp + fn + EPS))}
    return scores


# ---------------------------------------------------------------------------------------------------------------------
# Untrained models (serve_gate) and the command line
# ---------------------------------------------------------------------------------------------------------------------

def _frozen_config(cfg):
    """A plain copy of `cfg` with every ${...} worked out, and no pretrained weights to download."""
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    cfg.model.encoder_weights = None
    cfg.pretrain = None
    return cfg


def export_untrained(class_name: str, architecture: str, encoder: str, out: Path,
                     size: int = SERVER_INPUT_SIZE) -> dict:
    """Random-weight model of the configured architecture for `class_name` (cost is the same as a trained one)."""
    cfg = _frozen_config(compose_config([f"data={class_name}", f"architecture={architecture}", f"encoder={encoder}"]))
    return export_model(build_model(cfg), out, [class_name], size,
                        architecture=f"{cfg.model.arch}/{cfg.model.encoder_name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=SERVER_INPUT_SIZE)
    ap.add_argument("--checkpoint")
    ap.add_argument("--metadata", help="metadata.json of the training run (config + sweep results)")
    ap.add_argument("--random", action="store_true", help="untrained weights (needs no checkpoint)")
    ap.add_argument("--data", default="vegetation", help="with --random: data config (class)")
    ap.add_argument("--architecture", default="unet")
    ap.add_argument("--encoder", default="resnet34_imagenet")
    ap.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    a = ap.parse_args()
    if not a.random and not (a.checkpoint and a.metadata):
        raise SystemExit("give --checkpoint and --metadata, or --random")

    cfg = _frozen_config(load_cfg(a))          # weights come from the checkpoint; nothing is downloaded
    model = build_model(cfg)
    if a.checkpoint:
        state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict({k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}, strict=True)
    names = list(cfg.data.classes.keys()) if cfg.data.get("classes") else ["building"]
    threshold = best_threshold_without_tta(a.metadata, names[0]) if len(names) == 1 else None
    sidecar = export_model(model, Path(a.out), names, a.size, a.opset, threshold,
                           f"{cfg.model.arch}/{cfg.model.encoder_name}")
    print("[export] sidecar:", json.dumps(sidecar))


if __name__ == "__main__":
    main()
