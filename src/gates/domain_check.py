"""python -m src.gates.domain_check [hydra overrides]

Domain gate as its own ClearML Task: does PRODUCTION look like the training data? Compares the training split with the
production images (preflight.production.clearml_dataset_id or .dir; no labels needed). The labels are checked by
src.gates.label_check. Exit code 2 + Task failed when the shift is above preflight.domain_shift.max_shift.
Register the base task with NO extra arguments.
"""
from __future__ import annotations

from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from ..common import offline
from ..common.clearml_utils import Reporter, init_clearml
from ..data.tiles import resolve_root
from .production_shift import gate_production


@hydra.main(config_path="../../conf", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    cfg.clearml.task_name = "domain-check"                      # stable name: the pipeline finds the base task by it
    cfg = offline.apply(cfg)                                    # CHISEL_OFFLINE: local weights (feature=encoder), no ClearML
    task, cfg = init_clearml(cfg)
    gate_production(cfg, task, Reporter(task), resolve_root(cfg), Path(HydraConfig.get().runtime.output_dir))


if __name__ == "__main__":
    main()
