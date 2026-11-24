"""metadata.json: a frozen record of the run (config, versions, git, data and weight hashes, checkpoint, sweep,
preflight), plus the hashing helpers the Task's "Run" parameters use.

A sha256 is a fingerprint of some bytes: the same bytes always give the same 64 hex characters, and any change gives
different ones. Two runs with the same data sha256 read exactly the same files.
"""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from ..common.envinfo import git_state

READ_CHUNK_BYTES = 1 << 20                   # 1 MiB at a time, so a large checkpoint never sits in memory whole


# ---------------------------------------------------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    """sha256 of one file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(READ_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_state(state: dict) -> str:
    """Hash of a state_dict (names + tensor bytes): the same weights give the same hash on any machine."""
    digest = hashlib.sha256()
    for name in sorted(state):
        digest.update(name.encode())
        digest.update(state[name].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def data_fingerprint(root: Path, splits) -> dict:
    """Per split: number of tiles, one sha256 over every file (path + content, sorted) and the per-file hashes.
    Hidden files (.DS_Store, ...) are skipped; a split listed twice is done once."""
    fingerprint = {}
    for split in dict.fromkeys(splits):
        files = sorted(p for p in (root / split).rglob("*") if p.is_file() and not p.name.startswith("."))
        per_file = {str(p.relative_to(root)): sha256_file(p) for p in files}
        listing = "".join(f"{name}\t{file_hash}\n" for name, file_hash in per_file.items())
        fingerprint[split] = {"tiles": len(list((root / split / "images").glob("*.*"))),
                              "sha256": hashlib.sha256(listing.encode()).hexdigest(),
                              "files": per_file}
    return fingerprint


# ---------------------------------------------------------------------------------------------------------------------
# metadata.json
# ---------------------------------------------------------------------------------------------------------------------

def _clearml_block(task) -> dict | None:
    """Which ClearML Task made this run (None when ClearML was off)."""
    if task is None:
        return None
    return {"task_id": task.id, "project": task.get_project_name(), "name": task.name,
            "url": task.get_output_log_web_page(), "script": dict(task.get_script() or {})}


def _versions() -> dict:
    """Python, platform, torch / CUDA, the GPU, and every installed package with its version."""
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "packages": dict(sorted((d.metadata["Name"], d.version) for d in md.distributions()))}


def write_metadata(path: Path, cfg, task, ckpt_path, module, preflight, sweep_df, sweep_best, **extra) -> dict:
    """Write metadata.json and return its content. `extra` (data fingerprint, run facts, split.json, ...) is stored
    as top-level keys."""
    checkpoint = Path(ckpt_path)
    meta = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "clearml": _clearml_block(task),
        "git": git_state(),
        "checkpoint": {"path": checkpoint.name, "sha256": sha256_file(checkpoint),
                       "best_epoch": module.best_epoch, "best_val_iou": module.best_iou},
        "inference_defaults": {"tta": sweep_best["tta"], "threshold": sweep_best["threshold"],
                               "classes": list(module.names), "class_thresholds": sweep_best["class_thresholds"]},
        "sweep": {"best": sweep_best, "results": sweep_df.to_dict(orient="records")},
        "preflight": preflight,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "hydra_overrides": list(HydraConfig.get().overrides.task),
        "versions": _versions(),
        **extra,
    }
    Path(path).write_text(json.dumps(meta, indent=2, default=str))
    return meta
