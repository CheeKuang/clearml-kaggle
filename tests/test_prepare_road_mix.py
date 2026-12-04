"""src/data/prepare_road_mix.py on tiny made-up data: one OEM crop and two LoveDA tiles (one rural, one urban).

  python -m pytest tests/test_prepare_road_mix.py"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import prepare_road_mix as mix  # noqa: E402


def _png(path: Path, array: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def _make_sources(tmp: Path):
    oem_mask = np.zeros((416, 416), np.uint8)
    oem_mask[:, :100] = 4                                    # OEM road
    oem_mask[:, 100:200] = 8                                 # OEM building: must NOT become road
    _png(tmp / "oem/train/images/a_0_0.png", np.full((416, 416, 3), 90, np.uint8))
    _png(tmp / "oem/train/masks/a_0_0.png", oem_mask)
    for split in ("train", "val"):                           # the other split must exist, even if empty
        (tmp / "oem" / split / "images").mkdir(parents=True, exist_ok=True)
        (tmp / "oem" / split / "masks").mkdir(parents=True, exist_ok=True)
    mask = np.zeros((1024, 1024), np.uint8)
    mask[:, :256] = 3                                        # LoveDA road: a quarter of the tile
    mask[:, 256:512] = 2                                     # LoveDA building: must NOT become road
    for tile in (2600, 3600):                                # 2600 is rural, 3600 is urban
        _png(tmp / f"loveda/images/{tile}.png", np.full((1024, 1024, 3), 120, np.uint8))
        _png(tmp / f"loveda/masks/{tile}.png", mask)


def test_masks_are_binary_road_and_only_rural_tiles_are_used(tmp_path):
    _make_sources(tmp_path)
    mix.main(["--oem", str(tmp_path / "oem"), "--loveda", str(tmp_path / "loveda"), "--out", str(tmp_path / "out"),
              "--rural-ids", "2522-3513", "--val-frac", "0.0"])
    out = tmp_path / "out"
    names = sorted(p.name for p in (out / "train/images").glob("*.png"))
    assert "oem_a_0_0.png" in names
    rural = [n for n in names if n.startswith("loveda_rural_")]
    assert len(rural) == 4 and all("_2600_" in n for n in rural)          # 512 px -> 2 x 2 crops; the urban tile is left out
    for name in names:
        mask = np.array(Image.open(out / "train/masks" / name))
        assert set(np.unique(mask)) <= {0, 255}
        assert Image.open(out / "train/images" / name).size == (416, 416)
    oem = np.array(Image.open(out / "train/masks/oem_a_0_0.png"))
    assert (oem[:, :100] == 255).all() and (oem[:, 100:200] == 0).all()    # only the road id counts
    crop = np.array(Image.open(out / "train/masks/loveda_rural_2600_0_0.png"))
    assert abs((crop > 0).mean() - 128 / 416) < 0.01                       # road = the first 256 of 1024 px = 128 of 512 px


def test_crops_of_one_tile_stay_on_one_side(tmp_path):
    _make_sources(tmp_path)
    for tile in (2601, 2602, 2603, 2604):                                  # more rural tiles so some land in val
        for sub in ("images", "masks"):
            src = tmp_path / "loveda" / sub / "2600.png"
            Image.open(src).save(tmp_path / "loveda" / sub / f"{tile}.png")
    mix.main(["--oem", str(tmp_path / "oem"), "--loveda", str(tmp_path / "loveda"), "--out", str(tmp_path / "out"),
              "--rural-ids", "2522-3513", "--val-frac", "0.4"])
    out = tmp_path / "out"
    side = {}
    for split in ("train", "val"):
        for p in (out / split / "images").glob("loveda_rural_*.png"):
            tile = p.name.split("_")[2]
            assert side.setdefault(tile, split) == split
    assert set(side.values()) == {"train", "val"}


def test_parse_ids():
    assert mix.parse_ids("5-7,10") == {5, 6, 7, 10}
