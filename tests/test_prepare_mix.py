"""src/data/prepare_mix.py for the BUILDING class on tiny made-up data (the road class is covered by test_prepare_road_mix.py).

  python -m pytest tests/test_prepare_mix.py"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import prepare_mix as mix  # noqa: E402


def _png(path: Path, array: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def _sources(tmp: Path):
    oem = np.zeros((416, 416), np.uint8)
    oem[:, :100] = 8                                         # OEM building
    oem[:, 100:200] = 4                                      # OEM road: must NOT count for buildings
    _png(tmp / "oem/train/images/a_0_0.png", np.full((416, 416, 3), 90, np.uint8))
    _png(tmp / "oem/train/masks/a_0_0.png", oem)
    for split in ("train", "val"):
        for sub in ("images", "masks"):
            (tmp / "oem" / split / sub).mkdir(parents=True, exist_ok=True)
    lov = np.zeros((1024, 1024), np.uint8)
    lov[:, :256] = 2                                         # LoveDA building
    lov[:, 256:512] = 3                                      # LoveDA road: must NOT count for buildings
    for tile in (2600, 3600):                                # 2600 rural, 3600 urban
        _png(tmp / f"loveda/images/{tile}.png", np.full((1024, 1024, 3), 120, np.uint8))
        _png(tmp / f"loveda/masks/{tile}.png", lov)


def test_building_masks_use_the_building_ids_only(tmp_path):
    _sources(tmp_path)
    mix.main(["--cls", "building", "--oem", str(tmp_path / "oem"), "--loveda", str(tmp_path / "loveda"),
              "--out", str(tmp_path / "out"), "--rural-ids", "2522-3513", "--val-frac", "0.0"])
    out = tmp_path / "out"
    oem = np.array(Image.open(out / "train/masks/oem_a_0_0.png"))
    assert (oem[:, :100] == 255).all() and (oem[:, 100:200] == 0).all()
    crop = np.array(Image.open(out / "train/masks/loveda_rural_2600_0_0.png"))
    assert set(np.unique(crop)) <= {0, 255} and abs((crop > 0).mean() - 128 / 416) < 0.01
    assert not list((out / "train/images").glob("loveda_rural_3600_*"))            # the urban tile is left out
    assert mix.json.loads((out / "split.json").read_text())["class"] == "building"


def test_urban_tiles_can_be_added_with_rural_ids(tmp_path):
    _sources(tmp_path)
    mix.main(["--cls", "building", "--oem", str(tmp_path / "oem"), "--loveda", str(tmp_path / "loveda"),
              "--out", str(tmp_path / "out"), "--rural-ids", "2522-4190", "--val-frac", "0.0"])
    assert list((tmp_path / "out/train/images").glob("loveda_rural_3600_*"))
