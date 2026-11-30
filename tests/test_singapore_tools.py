"""tools/singapore_export.py (Label Studio -> a test set version) and tools/score_singapore.py (score models on it).

The score test runs a tiny ONNX model whose "probability" is the brightness of the pixel, through the Chisel server's own
slicer (read only), so the right answer is known by hand: a bright rectangle in a crop is the class.

  .venv/bin/python -m pytest tests/test_singapore_tools.py"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import score_singapore, singapore_export  # noqa: E402

pytestmark = pytest.mark.skipif(not (score_singapore.DEFAULT_SERVER / "libs" / "slice_inference.py").exists(),
                                reason="the Chisel server code is not on this machine")

CROP, TILE = 1500, 640                       # a crop of 2 x 2 server slices (padded to 2560), one labelled tile in it
ROW = COL = 600
BLOB = (700, 800, 700, 800)                  # the class: rows 700..800, cols 700..800 of the crop = 10 000 pixels


def brightness_model(path: Path) -> None:
    """images (1, 3, 1280, 1280) -> probs (1, 1, 1280, 1280) = the mean of the three channels."""
    node = helper.make_node("ReduceMean", ["images"], ["probs"], axes=[1], keepdims=1)
    graph = helper.make_graph(
        [node], "brightness", [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 1280, 1280])],
        [helper.make_tensor_value_info("probs", TensorProto.FLOAT, [1, 1, 1280, 1280])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.save(model, str(path))
    Path(str(path) + ".json").write_text(json.dumps({"threshold": 0.5}))


def make_set(tmp: Path, truth_rows: tuple[int, int, int, int]) -> tuple[Path, Path, Path]:
    """models folder, crops folder, test set folder. The crop has a bright blob; the labelled tile's mask is `truth_rows`."""
    models, crops, test = tmp / "models", tmp / "crops", tmp / "test"
    for folder in (models, crops, test / "images", test / "masks" / "road"):
        folder.mkdir(parents=True)
    brightness_model(models / "road.onnx")

    rgba = np.zeros((CROP, CROP, 4), np.uint8)
    rgba[..., 3] = 255
    rgba[:100, :100, 3] = 0                                                   # outside the drawn circle: never counted
    r0, r1, c0, c1 = BLOB
    rgba[r0:r1, c0:c1, :3] = 255
    cv2.imwrite(str(crops / "crop.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))

    cv2.imwrite(str(test / "images" / "t1.png"), cv2.cvtColor(rgba[ROW:ROW + TILE, COL:COL + TILE, :3], cv2.COLOR_RGB2BGR))
    truth = np.zeros((TILE, TILE), np.uint8)
    a0, a1, b0, b1 = truth_rows
    truth[a0 - ROW:a1 - ROW, b0 - COL:b1 - COL] = 255
    cv2.imwrite(str(test / "masks" / "road" / "t1.png"), truth)
    (test / "manifest.json").write_text(json.dumps({"version": "v1", "classes": ["road"], "tile_size": TILE, "tiles": {
        "t1": {"crop": "crop.png", "row": ROW, "col": COL, "type": "cbd", "area": "x", "size": [TILE, TILE], "version": "v1"}}}))
    return models, crops, test


def run(tmp_path, truth, overlap=0.0):
    models, crops, test = make_set(tmp_path, truth)
    server = score_singapore.load_server_code(score_singapore.DEFAULT_SERVER)
    return score_singapore.score(score_singapore.find_models(models, None), test, crops, server, overlap)


def test_a_perfect_mask_scores_iou_1(tmp_path):
    result = run(tmp_path, BLOB)
    s = result["classes"]["road"]["overall"]
    assert (s["tp"], s["fp"], s["fn"]) == (10_000, 0, 0) and s["iou"] == pytest.approx(1.0)
    assert result["thresholds"] == {"road": 0.5}
    assert set(result["classes"]["road"]) == {"overall", "version: v1", "type: cbd"}


def test_a_label_that_covers_twice_the_blob_scores_iou_half(tmp_path):
    """The model finds 10 000 px; the label says 20 000 px: tp 10 000, fn 10 000, IoU = 10 000 / 20 000."""
    s = run(tmp_path, (700, 900, 700, 800))["classes"]["road"]["overall"]
    assert (s["tp"], s["fp"], s["fn"]) == (10_000, 0, 10_000) and s["iou"] == pytest.approx(0.5)
    assert s["precision"] == pytest.approx(1.0) and s["recall"] == pytest.approx(0.5)


def test_overlapping_slices_give_the_same_answer_on_a_simple_scene(tmp_path):
    assert run(tmp_path, BLOB, overlap=0.2)["classes"]["road"]["overall"]["iou"] == pytest.approx(1.0)


def test_pixels_outside_the_drawn_area_are_not_counted():
    pred = np.ones((4, 4), bool)
    truth = np.zeros((4, 4), bool)
    visible = np.ones((4, 4), bool)
    visible[:2] = False                                                       # the top half is outside the circle
    assert list(score_singapore.tile_counts(pred, truth, visible)) == [0, 8, 0]


def test_a_class_that_is_nowhere_has_no_score_not_zero():
    assert score_singapore.scores(np.zeros(3, np.int64))["iou"] is None
    assert score_singapore.scores(np.array([0, 5, 0]))["iou"] == 0.0           # predicted something that is not there: a real 0


def test_the_wrong_crops_folder_is_caught(tmp_path):
    models, crops, test = make_set(tmp_path, BLOB)
    other = np.zeros((CROP, CROP, 4), np.uint8)
    other[..., 3] = 255
    cv2.imwrite(str(crops / "crop.png"), other)                               # same name, different pixels
    with pytest.raises(SystemExit, match="not the cutout"):
        score_singapore.score(score_singapore.find_models(models, None), test, crops,
                              score_singapore.load_server_code(score_singapore.DEFAULT_SERVER))


def test_a_model_without_an_info_file_threshold_is_refused(tmp_path):
    models = tmp_path / "m"
    models.mkdir()
    brightness_model(models / "road.onnx")
    (models / "road.onnx.json").write_text("{}")
    with pytest.raises(SystemExit, match="threshold"):
        score_singapore.find_models(models, None)


# ---------------------------------------------------------------------------------------------------------------------
# the export from Label Studio (the RLE decoder lives in the Label Studio venv, so it is replaced here)
# ---------------------------------------------------------------------------------------------------------------------

def make_ls_project(tmp: Path):
    data = tmp / "singapore"
    (data / "tiles").mkdir(parents=True)
    with open(data / "tiles.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "crop", "type", "area", "row", "col", "scratch"])
        for name, row in (("a_r1c1", 640), ("a_r2c2", 1280), ("a_r3c3", 1920)):
            w.writerow([name, "a.png", "cbd", "a", row, 640, 0])
            cv2.imwrite(str(data / "tiles" / f"{name}.png"), np.full((TILE, TILE, 3), 7, np.uint8))
    painted = np.zeros((TILE, TILE), bool)
    painted[10:20, 10:20] = True
    rle = lambda label: {"type": "brushlabels", "original_width": TILE, "original_height": TILE,   # noqa: E731
                         "value": {"rle": "painted", "brushlabels": [label]}}
    export = [
        {"data": {"tile": "a_r1c1"}, "annotations": [{"was_cancelled": False, "updated_at": "2026-12-01", "result": [rle("road")]}]},
        {"data": {"tile": "a_r2c2"}, "annotations": [{"was_cancelled": False, "updated_at": "2026-12-01", "result": []}]},
        {"data": {"tile": "a_r3c3"}, "annotations": [{"was_cancelled": True, "updated_at": "2026-12-01", "result": [rle("road")]}]},
    ]
    (tmp / "export.json").write_text(json.dumps(export))
    return data, tmp / "export.json", painted


def test_export_keeps_submitted_tiles_and_writes_a_mask_per_class(tmp_path, monkeypatch):
    data, export_json, painted = make_ls_project(tmp_path)
    monkeypatch.setattr(singapore_export, "decode_mask", lambda rle, h, w: painted)
    out = tmp_path / "v1"
    manifest = singapore_export.export(export_json, data, out, "v1")
    assert sorted(manifest["tiles"]) == ["a_r1c1", "a_r2c2"]                  # the cancelled one is left out
    assert manifest["not_labelled"] == ["a_r3c3"]
    assert manifest["tiles"]["a_r1c1"]["row"] == 640 and manifest["tiles"]["a_r1c1"]["version"] == "v1"
    for name in singapore_export.CLASSES:                                    # every class has a mask for every labelled tile
        assert (out / "masks" / name / "a_r2c2.png").exists()
    road = cv2.imread(str(out / "masks" / "road" / "a_r1c1.png"), 0)
    assert set(np.unique(road)) == {0, 255} and (road > 0).sum() == 100
    assert not cv2.imread(str(out / "masks" / "road" / "a_r2c2.png"), 0).any()   # an empty annotation = nothing there
    assert not cv2.imread(str(out / "masks" / "water" / "a_r1c1.png"), 0).any()


def test_a_version_is_never_overwritten(tmp_path, monkeypatch):
    data, export_json, painted = make_ls_project(tmp_path)
    monkeypatch.setattr(singapore_export, "decode_mask", lambda rle, h, w: painted)
    singapore_export.export(export_json, data, tmp_path / "v1", "v1")
    with pytest.raises(SystemExit, match="never edited in place"):
        singapore_export.export(export_json, data, tmp_path / "v1", "v1")


def test_an_unknown_label_is_an_error(tmp_path, monkeypatch):
    data, export_json, painted = make_ls_project(tmp_path)
    monkeypatch.setattr(singapore_export, "decode_mask", lambda rle, h, w: painted)
    tasks = json.loads(export_json.read_text())
    tasks[0]["annotations"][0]["result"][0]["value"]["brushlabels"] = ["bridge"]
    export_json.write_text(json.dumps(tasks))
    with pytest.raises(SystemExit, match="unknown label"):
        singapore_export.export(export_json, data, tmp_path / "v1", "v1")
