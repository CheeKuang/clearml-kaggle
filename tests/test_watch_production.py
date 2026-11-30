"""tools/watch_production.py: the image-shift signal and the model-uncertainty signal, on synthetic crops with known answers.

  .venv/bin/python -m pytest tests/test_watch_production.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.test_singapore_tools import brightness_model  # noqa: E402
from tools import score_singapore, watch_production  # noqa: E402

pytestmark = pytest.mark.skipif(not (score_singapore.DEFAULT_SERVER / "libs" / "slice_inference.py").exists(),
                                reason="the Chisel server code is not on this machine")
SIZE = 1500


def write_crops(folder: Path, base: int, seed: int, count: int = 12) -> Path:
    """`count` opaque RGBA crops of noise around brightness `base` (each crop a little different, so there is a spread)."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(count):
        level = base + int(rng.integers(-12, 13))
        rgb = np.clip(rng.normal(level, 20, (SIZE, SIZE, 3)), 1, 254).astype(np.uint8)
        rgba = np.dstack([rgb, np.full((SIZE, SIZE), 255, np.uint8)])
        cv2.imwrite(str(folder / f"c{i}.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    return folder


def test_darker_new_crops_are_far_from_the_known_ones_and_same_looking_crops_are_not(tmp_path):
    known = write_crops(tmp_path / "known", base=90, seed=0)
    same = write_crops(tmp_path / "same", base=90, seed=1)
    brighter = write_crops(tmp_path / "bright", base=190, seed=2)
    assert watch_production.image_signals(brighter, known, None)["new_vs_known"] > 0.5
    assert watch_production.image_signals(same, known, None)["new_vs_known"] < 0.3
    gaps = watch_production.image_signals(brighter, known, None)["gaps_vs_known"]
    assert gaps["mean_R"] > 1 and gaps["mean_G"] > 1                         # "+" = the new crops are brighter


def test_uncertain_share_is_the_pixels_marked_at_low_but_not_at_high_threshold(tmp_path):
    """White blob (brightness 1.0) is certain; grey blob (0.6) is marked at 0.3 and at 0.5 but not at 0.7."""
    models = tmp_path / "models"
    models.mkdir()
    brightness_model(models / "road.onnx")                                    # probability = brightness, threshold 0.5
    crops = tmp_path / "crops"
    crops.mkdir()
    rgba = np.zeros((SIZE, SIZE, 4), np.uint8)
    rgba[..., 3] = 255
    rgba[300:400, 300:400, :3] = 255                                          # 10 000 px, certain
    rgba[800:900, 800:900, :3] = 153                                          # 10 000 px, 0.6: uncertain
    cv2.imwrite(str(crops / "c.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))

    found = score_singapore.find_models(models, None)
    out = watch_production.uncertainty_signals(crops, found, score_singapore.load_server_code(score_singapore.DEFAULT_SERVER), 0.2)
    drawn = SIZE * SIZE
    assert out["road"]["area"] == pytest.approx(20_000 / drawn)
    assert out["road"]["uncertain"] == pytest.approx(10_000 / drawn)
    assert found["road"].threshold == 0.5                                     # put back after the three passes


def test_changes_reports_the_difference_for_every_shared_number():
    now = {"images": {"new_vs_known": 0.6, "new_images": 20}, "models": {"road": {"area": 0.10, "uncertain": 0.04}}}
    before = {"images": {"new_vs_known": 0.2, "new_images": 18}, "models": {"road": {"area": 0.12}}}
    delta = watch_production.changes(now, before)
    assert delta == pytest.approx({"images.new_vs_known": 0.4, "images.new_images": 2, "models.road.area": -0.02})


def test_the_report_prints_with_and_without_a_previous_run(capsys):
    report = {"band": 0.2, "images": {"new_images": 3, "known_images": 18, "new_vs_known": 0.4, "gaps_vs_known": {"std_B": -1.1, "mean_R": 0.2, "p5_G": 0.1}},
              "models": {"road": {"area": 0.1, "uncertain": 0.03, "crops": 3}}}
    watch_production.print_report(report, None)
    watch_production.print_report(report, report)
    text = capsys.readouterr().out
    assert "less contrast in B" in text and "(+0.00 since last)" in text
