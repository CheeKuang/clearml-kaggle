"""One ClearML Dataset per class in the pipeline plan (classes.<n>.dataset_id, --dataset CLASS=ID). plan() only.

  python -m pytest tests/test_pipeline_datasets.py"""
import sys
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.orchestration.pipeline import plan  # noqa: E402

KEY = "Overrides/data.clearml_dataset_id"


def steps(**class_ids):
    cfg = OmegaConf.load(ROOT / "pipeline/pipeline_chisel.yaml")
    for name, dataset_id in class_ids.items():
        cfg.classes[name].dataset_id = dataset_id
    return {s["name"]: s["parameter_override"] for s in plan(cfg, ["road", "water"])}


def test_each_train_step_gets_its_own_dataset():
    s = steps(road="ROAD", water="WATER")
    assert s["train_road"][KEY] == "ROAD" and s["train_water"][KEY] == "WATER"


def test_domain_check_uses_the_first_class_dataset_when_there_is_no_global_one():
    assert steps(road="ROAD", water="WATER")["domain_check"][KEY] == "ROAD"


def test_a_class_without_an_id_has_none_so_the_launch_check_can_refuse():
    s = steps(road="ROAD")
    assert KEY not in s["train_water"] and KEY in s["train_road"]


def test_the_chisel_data_configs_exist_for_every_class():
    cfg = OmegaConf.load(ROOT / "pipeline/pipeline_chisel.yaml")
    for name, c in cfg.classes.items():
        assert OmegaConf.load(ROOT / "conf/data" / f"{c.data}.yaml").classes == {name: [255]}
