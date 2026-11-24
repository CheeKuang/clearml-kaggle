"""src/data/scenes.py and the leakage gate (src/gates/leakage_check.py): no ClearML, no data.

  python -m pytest tests/test_leakage_gate.py"""
import json
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common.clearml_utils import Reporter  # noqa: E402
from src.data.scenes import find_leaks, scene_of, scenes_of  # noqa: E402
from src.gates import leakage_check as lc  # noqa: E402

TRAIN_VAL = ["split.json", "train/images/aachen_10_0_0.png", "train/images/aachen_10_0_417.png", "train/masks/aachen_10_0_0.png",
             "val/images/vienna_3_0_0.png"]


@pytest.mark.parametrize("name, scene", [
    ("aachen_10_0_417.png", "aachen_10"),
    ("al_qurnah_5_0_0.png", "al_qurnah_5"),                 # a region name with "_" in it
    ("sgp-cbd_bugis_1920_640.png", "sgp-cbd_bugis"),
    ("train/images/aachen_10_0_0.png", "aachen_10"),        # a path works too
])
def test_scene_of(name, scene):
    assert scene_of(name) == scene


def test_only_files_in_an_images_folder_count():
    assert scenes_of(TRAIN_VAL) == {"aachen_10", "vienna_3"}        # masks/ and split.json are ignored


def test_two_crops_of_one_scene_are_one_scene():
    assert find_leaks(TRAIN_VAL, ["images/aachen_10_0_834.png"]) == {
        "train_val_scenes": 2, "test_scenes": 1, "shared_scenes": 1, "shared": ["aachen_10"], "leaked": True}


def test_same_region_other_scene_is_not_shared():
    r = find_leaks(TRAIN_VAL, ["images/aachen_11_0_0.png", "images/paris_1_0_0.png"])
    assert r["leaked"] is False and r["shared"] == [] and r["test_scenes"] == 2


def test_gate_mode_stops_on_a_leak_and_diagnostic_does_not():
    leak = ["images/vienna_3_0_0.png"]
    g = lc.check_leakage(TRAIN_VAL, leak, "gate")
    d = lc.check_leakage(TRAIN_VAL, leak, "diagnostic")
    assert (g["leaked"], g["failed"]) == (True, True)
    assert (d["leaked"], d["failed"]) == (True, False)               # same numbers, the pipeline goes on
    assert lc.check_leakage(TRAIN_VAL, ["images/paris_1_0_0.png"], "gate")["failed"] is False


def test_bad_mode_and_empty_test_set_are_errors_not_silent_passes():
    with pytest.raises(ValueError, match="leakage.mode"):
        lc.check_leakage(TRAIN_VAL, ["images/paris_1_0_0.png"], "warn")
    with pytest.raises(ValueError, match="no images"):
        lc.check_leakage(TRAIN_VAL, ["manifest.json", "masks/road/paris_1_0_0.png"], "gate")   # a "pass" on nothing is a bug


def _cfg(mode):
    return OmegaConf.create({"data": {"clearml_dataset_id": "TV", "clearml_test_dataset_id": "TE"}, "leakage": {"mode": mode}})


def test_gate_task_exits_with_code_2_and_writes_its_report(monkeypatch, tmp_path):
    files = {"TV": TRAIN_VAL, "TE": ["images/vienna_3_0_0.png", "images/paris_1_0_0.png"]}
    monkeypatch.setattr(lc, "dataset_files", lambda ds_id: files[ds_id])
    with pytest.raises(SystemExit) as e:
        lc.gate_leakage(_cfg("gate"), None, Reporter(None), tmp_path)
    assert e.value.code == 2
    assert json.loads((tmp_path / "leakage_check.json").read_text())["shared"] == ["vienna_3"]
    assert lc.gate_leakage(_cfg("diagnostic"), None, Reporter(None), tmp_path)["leaked"] is True      # reports, does not stop


def test_gate_needs_both_dataset_ids():
    cfg = OmegaConf.create({"data": {"clearml_dataset_id": "TV", "clearml_test_dataset_id": None}, "leakage": {"mode": "gate"}})
    with pytest.raises(SystemExit, match="clearml_test_dataset_id"):
        lc.gate_leakage(cfg, None, Reporter(None), Path("."))
