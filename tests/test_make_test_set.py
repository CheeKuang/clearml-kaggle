"""The frozen test set builder (src/data/make_test_set.py) on tiny made-up sources: no network, no ClearML, no real data.

  python -m pytest tests/test_make_test_set.py"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import make_test_set as mts  # noqa: E402

CLASSES = ["building", "road", "water", "vegetation"]
# A projected CRS (metres) as WKT: writing "EPSG:3857" needs proj.db, and a PROJ_DATA pointing at another install breaks that.
WKT = ('PROJCS["m",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],'
       'UNIT["Degree",0.0174532925199433]],PROJECTION["Mercator"],UNIT["Meter",1.0]]')


def _oem_scene(src: Path, region: str, n: int):
    """A 40 x 40 px scene at 0.3 m/px (resampled to 0.6 m: 20 x 20, exactly half). Four blocks of known ids:
    top-left 8 building, top-right 4 road, bottom-left 6 water | 5 tree, bottom-right 7 agriculture over 0 unlabeled."""
    import rasterio
    from rasterio.crs import CRS
    from rasterio.transform import from_origin

    lab = np.zeros((40, 40), np.uint8)
    lab[:20, :20], lab[:20, 20:] = 8, 4
    lab[20:, :10], lab[20:, 10:20] = 6, 5
    lab[20:30, 20:], lab[30:, 20:] = 7, 0
    img = np.random.default_rng(n).integers(0, 255, (3, 40, 40), dtype=np.uint8)
    for kind, arr in (("images", img), ("labels", lab[None])):
        (src / region / kind).mkdir(parents=True, exist_ok=True)
        with rasterio.open(src / region / kind / f"{region}_{n}.tif", "w", driver="GTiff", height=40, width=40, count=arr.shape[0],
                           dtype="uint8", crs=CRS.from_wkt(WKT), transform=from_origin(0, 0, 0.3, 0.3)) as d:
            d.write(arr)


def _train_val(folder: Path, *names: str) -> Path:
    for n in names:
        (folder / "train" / "images").mkdir(parents=True, exist_ok=True)
        (folder / "train" / "images" / n).write_bytes(b"x")
    return folder


def _singapore(folder: Path, tiles: list[tuple[str, str, int, int]], skip_mask: tuple[str, str] | None = None):
    for c in ["images", *[f"masks/{k}" for k in CLASSES]]:
        (folder / c).mkdir(parents=True, exist_ok=True)
    with open(folder / "tiles.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "crop", "type", "area", "row", "col", "scratch"])
        for tid, crop, row, col in tiles:
            w.writerow([tid, crop, "cbd", "x", row, col, 0])
            Image.fromarray(np.full((16, 16, 3), 120, np.uint8)).save(folder / "images" / f"{tid}.png")
            for k in CLASSES:
                m = np.zeros((16, 16), np.uint8)
                if k == "road":
                    m[:4] = 1                                   # any value > 0 is the class
                if skip_mask != (tid, k):
                    Image.fromarray(m).save(folder / "masks" / k / f"{tid}.png")


def test_class_definitions_come_from_conf_and_vegetation_is_trees_only():
    assert mts.class_ids() == {"building": [8], "road": [4], "water": [6], "vegetation": [5]}


def test_binary_masks_are_0_or_255_one_per_class():
    lab = np.array([[8, 4], [5, 7]], np.uint8)
    m = mts.binary_masks(lab, mts.class_ids())
    assert {k: v.tolist() for k, v in m.items()} == {
        "building": [[255, 0], [0, 0]], "road": [[0, 255], [0, 0]], "water": [[0, 0], [0, 0]],
        "vegetation": [[0, 0], [255, 0]]}                      # 7 = agriculture is NOT vegetation


def test_oem_scene_is_kept_whole_resampled_and_binary(tmp_path):
    src, out = tmp_path / "oem", tmp_path / "out"
    _oem_scene(src, "khartoum", 1)
    against = _train_val(tmp_path / "tv", "aachen_10_0_0.png")
    m = mts.run(str(src), None, str(against), str(out), regions=["khartoum"], gsd=0.6)
    assert sorted(p.name for p in (out / "images").iterdir()) == ["khartoum_1_0_0.png"]    # one whole scene, not crops
    assert Image.open(out / "images" / "khartoum_1_0_0.png").size == (20, 20)               # 40 px * 0.3 / 0.6
    px = {c: np.array(Image.open(out / "masks" / c / "khartoum_1_0_0.png")) for c in CLASSES}
    assert {c: int((a == 255).sum()) for c, a in px.items()} == {"building": 100, "road": 100, "water": 50, "vegetation": 50}
    assert all(set(np.unique(a)) <= {0, 255} for a in px.values())
    assert sum((a == 255) for a in px.values()).max() == 1                                  # no pixel in two classes
    assert m["scenes"][0]["unlabeled_px"] == 50 and m["scenes"][0]["source_gsd_m"] == 0.3
    assert json.loads((out / "manifest.json").read_text())["classes"]["vegetation"] == [5]


def test_a_scene_already_in_train_val_stops_everything_with_exit_code_2(tmp_path):
    src, out = tmp_path / "oem", tmp_path / "out"
    _oem_scene(src, "khartoum", 1)
    against = _train_val(tmp_path / "tv", "khartoum_1_0_417.png")     # another crop of the SAME scene
    with pytest.raises(SystemExit) as e:
        mts.run(str(src), None, str(against), str(out), regions=["khartoum"])
    assert e.value.code == 2 and not out.exists()


def test_another_scene_of_the_same_region_is_not_a_scene_leak(tmp_path):
    src = tmp_path / "oem"
    _oem_scene(src, "khartoum", 2)
    against = _train_val(tmp_path / "tv", "khartoum_1_0_0.png")        # scene khartoum_1; the test has khartoum_2
    assert mts.run(str(src), None, str(against), str(tmp_path / "o"), regions=["khartoum"], dry_run=True)["counts"]["oem"] == 1


def test_dry_run_writes_nothing_and_a_missing_region_is_named(tmp_path):
    src, out = tmp_path / "oem", tmp_path / "out"
    _oem_scene(src, "paris", 3)
    against = _train_val(tmp_path / "tv", "aachen_10_0_0.png")
    mts.run(str(src), None, str(against), str(out), regions=["paris"], dry_run=True)
    assert not out.exists()
    with pytest.raises(SystemExit, match="region 'rio' not found"):
        mts.run(str(src), None, str(against), str(out), regions=["rio"], dry_run=True)


def test_singapore_tiles_need_all_four_masks_and_are_named_like_oem_crops(tmp_path):
    sg, out = tmp_path / "sg", tmp_path / "out"
    _singapore(sg, [("cbd_bugis_r3c1", "cbd_bugis.png", 1920, 640), ("cbd_bugis_r2c3", "cbd_bugis.png", 1280, 1920)])
    against = _train_val(tmp_path / "tv", "aachen_10_0_0.png")
    m = mts.run(None, str(sg), str(against), str(out))
    assert sorted(p.name for p in (out / "images").iterdir()) == ["sgp-cbd_bugis_1280_1920.png", "sgp-cbd_bugis_1920_640.png"]
    assert {s["scene"] for s in m["scenes"]} == {"sgp-cbd_bugis"}                      # both tiles = one scene (the 2 km crop)
    assert int((np.array(Image.open(out / "masks" / "road" / "sgp-cbd_bugis_1920_640.png")) == 255).sum()) == 64
    sg2 = tmp_path / "sg2"
    _singapore(sg2, [("a_r1c1", "a.png", 0, 0)], skip_mask=("a_r1c1", "water"))
    with pytest.raises(SystemExit, match=r"masks/water/a_r1c1.png"):
        mts.run(None, str(sg2), str(against), str(tmp_path / "out2"))


def test_a_non_empty_out_folder_is_refused(tmp_path):
    src, out = tmp_path / "oem", tmp_path / "out"
    _oem_scene(src, "paris", 3)
    out.mkdir(); (out / "keep.txt").write_text("x")
    against = _train_val(tmp_path / "tv", "aachen_10_0_0.png")
    with pytest.raises(SystemExit, match="not empty"):
        mts.run(str(src), None, str(against), str(out), regions=["paris"])


# ---- source C: whole regions picked at random from a prepared oem_416 folder ----------------------------------------------

def _oem416(root: Path, layout: dict[str, list[str]]):
    """layout = {"train": [crop names], "val": [crop names]}. Every crop is 8 x 8: left half id 8 (building), right half id 7 (agriculture)."""
    for split, names in layout.items():
        (root / split / "images").mkdir(parents=True, exist_ok=True); (root / split / "masks").mkdir(parents=True, exist_ok=True)
        for n in names:
            lab = np.zeros((8, 8), np.uint8); lab[:, :4], lab[:, 4:] = 8, 7
            Image.fromarray(np.full((8, 8, 3), 90, np.uint8)).save(root / split / "images" / n)
            Image.fromarray(lab).save(root / split / "masks" / n)


LAYOUT = {"train": ["aachen_1_0_0.png", "aachen_1_0_8.png", "dhaka_4_0_0.png"],
          "val": ["vienna_2_0_0.png", "vienna_2_0_8.png", "vienna_3_0_0.png", "al_qurnah_5_0_0.png", "soriano_7_0_0.png", "soriano_7_8_0.png"]}


def test_pick_regions_is_reproducible_whole_regions_of_the_pool(tmp_path):
    _oem416(tmp_path, LAYOUT)
    a = mts.pick_regions(tmp_path, "val", 2, seed=42)
    assert a == mts.pick_regions(tmp_path, "val", 2, seed=42)                 # same seed, same regions
    assert set(a) <= {"vienna", "al_qurnah", "soriano"} and len(a) == 2       # only val regions; "al_qurnah" keeps its "_"
    assert any(mts.pick_regions(tmp_path, "val", 2, seed=s) != a for s in range(1, 30))      # the seed really changes the choice
    with pytest.raises(SystemExit, match="3 regions"):
        mts.pick_regions(tmp_path, "val", 4, seed=1)


def test_oem416_mode_writes_every_crop_of_the_chosen_regions_and_nothing_from_train(tmp_path):
    root, out = tmp_path / "oem_416", tmp_path / "out"
    _oem416(root, LAYOUT)
    m = mts.run(None, None, None, str(out), from_oem416=str(root), pool="val", n_regions=1, seed=3)
    chosen = m["oem416"]["chosen_regions"]
    want = sorted(n for n in LAYOUT["val"] if n.rsplit("_", 3)[0].rsplit("_", 1)[0] in chosen)      # every crop of the region(s)
    assert sorted(p.name for p in (out / "images").iterdir()) == want
    assert not set(p.name for p in (out / "images").iterdir()) & set(LAYOUT["train"])
    b = np.array(Image.open(out / "masks" / "building" / want[0])); v = np.array(Image.open(out / "masks" / "vegetation" / want[0]))
    assert int((b == 255).sum()) == 32 and int((v == 255).sum()) == 0         # left half building; right half is agriculture: NOT vegetation
    assert m["oem416"] == {"pool": "val", "seed": 3, "n_regions": 1, "chosen_regions": chosen}


def test_oem416_mode_refuses_against_and_warns_for_the_train_pool(tmp_path, capsys):
    root = tmp_path / "oem_416"
    _oem416(root, LAYOUT)
    with pytest.raises(SystemExit, match="do not combine"):
        mts.run(None, None, str(root), str(tmp_path / "o"), from_oem416=str(root))
    mts.run(None, None, None, str(tmp_path / "o2"), from_oem416=str(root), pool="train", n_regions=1, seed=1, dry_run=True)
    assert "HAVE SEEN these scenes" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="--against is required"):
        mts.run(str(tmp_path), None, None, str(tmp_path / "o3"))
