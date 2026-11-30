"""src/data/scenes.py (what a scene is, and which scenes two file lists share): no ClearML, no data.

  python -m pytest tests/test_scenes.py"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.scenes import find_leaks, scene_of, scenes_of  # noqa: E402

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
