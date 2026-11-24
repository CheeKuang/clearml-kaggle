"""python -m src.gates.leakage_check [hydra overrides]

Leakage gate as its own ClearML Task: is any SCENE in both the train/val dataset (data.clearml_dataset_id) and the frozen
test dataset (data.clearml_test_dataset_id)? A scene is the file name without its last two numbers (src/data/scenes.py).
There is no threshold: one shared scene is a leak. `leakage.mode` (conf/config.yaml, set in the pipeline YAML):
  gate        exit code 2 + Task failed when a scene is shared, so no training step is created
  diagnostic  the same numbers are logged and printed, the pipeline goes on
Register the base task with NO extra arguments (name: leakage-check). Reads only the dataset file lists: nothing is downloaded.
"""
from __future__ import annotations

import json
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from ..common.clearml_utils import Reporter, fail_gate, init_clearml
from ..data.scenes import dataset_files, find_leaks

MODES = ("gate", "diagnostic")


def check_leakage(train_val_files, test_files, mode: str) -> dict:
    """The decision, with no ClearML in it. Result of find_leaks plus `mode` and `failed` (True = the gate must stop the run)."""
    if mode not in MODES:
        raise ValueError(f"leakage.mode must be one of {MODES}, got {mode!r}")
    result = find_leaks(train_val_files, test_files)
    if result["test_scenes"] == 0:
        raise ValueError("the test dataset has no images (no file under an `images` folder): nothing to check")
    return {**result, "mode": mode, "failed": mode == "gate" and result["leaked"]}


def gate_leakage(cfg: DictConfig, task, reporter: Reporter, out_dir: Path) -> dict:
    train_id, test_id = cfg.data.get("clearml_dataset_id"), cfg.data.get("clearml_test_dataset_id")
    if not train_id or not test_id:
        raise SystemExit("leakage_check needs data.clearml_dataset_id (train/val) "
                         "and data.clearml_test_dataset_id (frozen test)")
    result = check_leakage(dataset_files(train_id), dataset_files(test_id), cfg.leakage.mode)
    result.update(train_val_dataset=train_id, test_dataset=test_id)
    reporter.single("leakage_shared_scenes", result["shared_scenes"])
    reporter.single("leakage_test_scenes", result["test_scenes"])
    path = out_dir / "leakage_check.json"
    path.write_text(json.dumps(result, indent=2))
    if task:
        task.upload_artifact("leakage_check", artifact_object=str(path))
    print(f"[leakage] {result['test_scenes']} test scenes, {result['train_val_scenes']} train/val scenes, "
          f"{result['shared_scenes']} shared (mode {result['mode']})", flush=True)
    if result["leaked"]:
        more = " ..." if result["shared_scenes"] > 20 else ""
        print(f"[leakage] shared scenes: {result['shared'][:20]}{more}", flush=True)
    if result["failed"]:
        fail_gate(task, "leakage_check",
                  f"{result['shared_scenes']} scene(s) are in both train/val and test: {result['shared'][:5]}")
    return result


@hydra.main(config_path="../../conf", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    cfg.clearml.task_name = "leakage-check"                     # stable name: the pipeline finds the base task by it
    task, cfg = init_clearml(cfg)
    gate_leakage(cfg, task, Reporter(task), Path(HydraConfig.get().runtime.output_dir))


if __name__ == "__main__":
    main()
