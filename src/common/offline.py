"""Run a config downloaded from ClearML on a machine with no network, without editing it.

Set once on the offline machine:
  CHISEL_OFFLINE=1         no ClearML at all (nothing is recorded outside the Hydra output dir)
  CHISEL_OFFLINE=record    ClearML offline mode: the run is recorded to a local zip; on a networked machine
                           `python -m tools.import_offline <zip>` turns it into a normal Task
  CHISEL_OFFLINE=airgap    a ClearML server and agent INSIDE the closed network, no internet: ClearML stays as
                           configured (Tasks, pipelines, agent queues all work); only the weights and datasets that
                           would be downloaded from the internet come from local files
  CHISEL_DATA=/data        where datasets live: <CHISEL_DATA>/<clearml_dataset_id>/ (a copy of the ClearML
                           Dataset) or <CHISEL_DATA>/<folder name of data.root>/
  CHISEL_WEIGHTS=./weights encoder files made online by `python -m src.export_weights` (default ./weights)

What changes in offline mode (every change is printed):
  * clearml.enabled -> false (or offline recording), execute_remotely -> false       (not in airgap)
  * pretrain.source smp (downloads at model build) -> local, from <CHISEL_WEIGHTS>/<encoder>_<weights>.pth
  * data.clearml_dataset_id / preflight.production.clearml_dataset_id -> the local copy (see local_dataset);
    airgap: the local copy when <CHISEL_DATA> has it, else the Dataset from the (internal) ClearML server

Separately, provenance.json (written next to the run's config.yaml, artifact `run_config`) records the commit,
package versions and data sha256 of a run; check_provenance() compares a new run against it, online or offline.
"""
from __future__ import annotations

import json
import os
from importlib import metadata
from pathlib import Path

from omegaconf import DictConfig, open_dict

# the packages whose version changes the numbers (or whether a config loads at all)
TRACKED_PACKAGES = ["torch", "segmentation-models-pytorch", "timm", "lightning", "numpy", "hydra-core", "omegaconf",
                    "onnx", "onnxruntime", "opencv-python-headless", "clearml"]


def mode() -> str | None:
    """None (online), "off" (CHISEL_OFFLINE=1), "record" (CHISEL_OFFLINE=record) or "airgap" (CHISEL_OFFLINE=airgap)."""
    v = os.environ.get("CHISEL_OFFLINE", "").strip().lower()
    if v in ("", "0", "false", "no"):
        return None
    return v if v in ("record", "airgap") else "off"


def weights_dir() -> Path:
    return Path(os.environ.get("CHISEL_WEIGHTS", "weights"))


def apply(cfg: DictConfig) -> DictConfig:
    """Rewrite `cfg` in place for an offline run. No-op when CHISEL_OFFLINE is not set."""
    m = mode()
    if not m:
        return cfg
    changes = []
    if m == "airgap":                          # the ClearML server is reachable: leave every clearml.* key alone
        with open_dict(cfg):
            changes += _local_weights(cfg)
        print(f"[offline] CHISEL_OFFLINE=airgap (internal ClearML server); config changes: {changes or 'none'}",
              flush=True)
        return cfg
    with open_dict(cfg):
        want = m == "record"                   # record: ClearML on, but writing to a local zip
        if bool(cfg.clearml.enabled) != want:
            cfg.clearml.enabled = want
            changes.append(f"clearml.enabled={str(want).lower()}")
        if cfg.clearml.get("execute_remotely"):
            cfg.clearml.execute_remotely = False
            changes.append("clearml.execute_remotely=false")
        changes += _local_weights(cfg)
    what = "ClearML offline recording" if m == "record" else "no ClearML"
    print(f"[offline] CHISEL_OFFLINE={os.environ['CHISEL_OFFLINE']} ({what})"
          f"; config changes: {changes or 'none'}", flush=True)
    return cfg


def _local_weights(cfg: DictConfig) -> list[str]:
    pre = cfg.get("pretrain")
    source = pre.get("source") if pre is not None else None
    if source == "torchgeo":
        print("[offline] WARNING: pretrain.source=torchgeo downloads weights unless they are in the torch hub cache "
              "(~/.cache/torch/hub/checkpoints) of this machine.", flush=True)
        return []
    if source != "smp" or not cfg.model.get("encoder_weights"):
        return []
    enc, w = cfg.model.encoder_name, cfg.model.encoder_weights
    path = weights_dir() / f"{enc}_{w}.pth"
    if not path.is_file():
        raise SystemExit(f"[offline] the config wants {enc} {w} weights, which smp would download. Make the file on a "
                         f"machine with internet and copy it here:\n  python -m src.export_weights --encoder {enc} "
                         f"--weights {w}   (writes weights/{enc}_{w}.pth)\nlooked for: {path.resolve()} (CHISEL_WEIGHTS)")
    cfg.model.encoder_weights = None
    cfg.pretrain.source = "local"
    cfg.pretrain.path = str(path)
    return ["model.encoder_weights=null", "pretrain.source=local", f"pretrain.path={path}"]


def _data_candidates(ds_id: str | None, root: str | Path | None) -> list[Path]:
    """<CHISEL_DATA>/<ds_id>, then <CHISEL_DATA>/<name of root> (only those CHISEL_DATA is set for)."""
    base = os.environ.get("CHISEL_DATA")
    out = []
    if base and ds_id:
        out.append(Path(base) / ds_id)
    if base and root:
        out.append(Path(base) / Path(root).name)
    return out


def dataset_folder(ds_id: str | None, root: str | Path | None = None) -> Path | None:
    """The local dataset folder for this mode, or None = use the normal path (ClearML Dataset.get, or root).
    off / record: local_dataset() (stops when there is none). airgap: the CHISEL_DATA copy when there is one,
    else None (the internal ClearML server has the Dataset). Online: None."""
    m = mode()
    if m in ("off", "record"):
        return local_dataset(ds_id, root)
    if m == "airgap":
        for c in _data_candidates(ds_id, root):
            if c.is_dir():
                print(f"[offline] dataset {ds_id or '(no id)'} -> {c}", flush=True)
                return c
    return None


def local_dataset(ds_id: str | None, root: str | Path | None = None) -> Path:
    """Offline stand-in for ClearML Dataset.get(ds_id).get_local_copy(): the first folder that exists of
    <CHISEL_DATA>/<ds_id>, <CHISEL_DATA>/<name of root>, root."""
    candidates = _data_candidates(ds_id, root)
    if root:
        candidates.append(Path(root))
    for c in candidates:
        if c.is_dir():
            print(f"[offline] dataset {ds_id or '(no id)'} -> {c}", flush=True)
            return c
    hint = (f"\nCopy it once from a machine with ClearML access:\n  python -c \"from clearml import Dataset; "
            f"print(Dataset.get(dataset_id='{ds_id}').get_local_copy())\"\nthen copy that folder to "
            f"<CHISEL_DATA>/{ds_id}/") if ds_id else ""
    raise SystemExit(f"[offline] dataset {ds_id or root} not found on this machine. Looked in: "
                     f"{[str(c) for c in candidates] or 'nothing (set CHISEL_DATA)'}{hint}")


def package_versions() -> dict:
    out = {}
    for p in TRACKED_PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def provenance(git: dict, data: dict, task_id: str | None) -> dict:
    return {"task_id": task_id, "commit": git["commit"],
            "uncommitted_changes": any(not s.startswith("??") for s in git["status"]),
            "packages": package_versions(),
            "data_sha256": {s: d["sha256"] for s, d in data.items()},
            "data_tiles": {s: d["tiles"] for s, d in data.items()}}


def config_dirs(hydra_cfg) -> list[Path]:
    """The folders Hydra read the primary config from (--config-dir, or the script's config_path)."""
    out = []
    for src in hydra_cfg.runtime.config_sources:
        if src.schema == "file" and src.provider in ("main", "command-line"):
            out.append(Path(src.path))
    return out


def check_provenance(dirs: list[Path], now: dict) -> list[str]:
    """Compare this run (`now`, same shape as provenance()) with a provenance.json next to the config it was
    started from. Prints the result and returns the differences ([] = same code, packages and data)."""
    found = next((d / "provenance.json" for d in dirs if (d / "provenance.json").is_file()), None)
    if found is None:
        return []
    then = json.loads(found.read_text())
    diffs = []
    if then.get("commit") and then["commit"] != now["commit"]:
        diffs.append(f"code: config from commit {then['commit'][:10]}, this checkout is {str(now['commit'])[:10]} "
                     f"(git checkout {then['commit'][:10]})")
    if then.get("uncommitted_changes"):
        diffs.append("code: the original run had uncommitted changes, so its exact code is not in git")
    for split, sha in (then.get("data_sha256") or {}).items():
        if now["data_sha256"].get(split) not in (None, sha):
            diffs.append(f"data: {split} differs ({then['data_tiles'].get(split)} tiles then, "
                         f"{now['data_tiles'].get(split)} now)")
    for p, v in (then.get("packages") or {}).items():
        if v and now["packages"].get(p) != v:
            diffs.append(f"package: {p} {v} then, {now['packages'].get(p)} now")
    src = f"task {then['task_id']}" if then.get("task_id") else str(found)
    if diffs:
        print(f"[reproduce] WARNING: this run differs from {src}:\n  " + "\n  ".join(diffs), flush=True)
    else:
        print(f"[reproduce] same commit, packages and data as {src}", flush=True)
    return diffs
