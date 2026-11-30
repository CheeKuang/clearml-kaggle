"""Has production changed? Run this by hand on the newest Chisel crops, about once a month. It needs NO labels.

  .venv/bin/python tools/watch_production.py --new <folder of new RGBA crops> --models <folder with <class>.onnx + info files> \\
      [--known data/singapore_raw] [--train data/oem_416] [--previous watch_last.json] [--out watch_now.json]

Two kinds of signal, and numbers only (no pass / fail: you read them against the previous report):
  1. Do the images look different?  The colour-statistics shift score of src/gates/production_shift.py between
     the NEW crops and the production crops we already know (--known), and between the new crops and the training data.
     The known-vs-train score is printed beside them as the reference, and the colour numbers that differ most are named.
  2. Is the model unsure?  Each crop goes through the Chisel server's own slicer (as tools/score_singapore.py does), and per
     class this reports the share of the drawn area that is predicted, and the share that is UNCERTAIN: marked at a
     threshold `band` below the info-file threshold, but not at `band` above it. A jump in the uncertain share, or a class
     whose predicted area halves, shows the model struggling on imagery nobody has labelled yet.
With --previous, every number is also shown as a change from the last report. Save each run with --out, so the next one has one.

What to do when it shows a change: label tiles from the newest crops (tools/singapore_labelstudio_setup.py), export them as a
new version (tools/singapore_export.py --version v2), and score the deployed and the candidate models on it
(tools/score_singapore.py). A test set version is never edited in place.

Words used below:
  shift score   0 = the two sets of images are mixed as much as chance, 1 = fully separated (read it against the reference)
  band          how far below / above the info-file threshold the uncertain pixels are looked for (--band, default 0.2)
  drawn area    the pixels of a crop with alpha > 0 (the circle Chisel actually draws)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gates.preflight import knn_interleaving, stats_features                      # noqa: E402
from src.gates.production_shift import (feature_gaps, gap_in_words, largest_gaps,     # noqa: E402
                                        list_images, production_set, split_set)
from tools import score_singapore                                                      # noqa: E402

TILE, N_WINDOWS, PER_IMAGE, K, SEED = 416, 300, 8, 10, 0       # the same window settings as the domain_check gate


def shift(a_features: np.ndarray, b_features: np.ndarray) -> float:
    return knn_interleaving(a_features, b_features, K)["shift_score"]


def image_signals(new: Path, known: Path, train: Path | None) -> dict:
    """Shift scores of the new crops against the known production crops and (if given) the training data, and the
    colour numbers that differ most from the known crops."""
    new_set, new_used, _ = production_set(new, TILE, N_WINDOWS, PER_IMAGE, SEED)
    known_set, known_used, _ = production_set(known, TILE, N_WINDOWS, PER_IMAGE, SEED)
    f_new, f_known = stats_features(new_set), stats_features(known_set)
    out = {"new_images": new_used, "known_images": known_used, "new_vs_known": shift(f_known, f_new),
           "gaps_vs_known": {n: round(g, 2) for n, g in feature_gaps(f_known, f_new).items()}}
    if train is not None:
        f_train = stats_features(split_set(train, "train", N_WINDOWS, SEED, 255.0))
        out |= {"new_vs_train": shift(f_train, f_new), "known_vs_train": shift(f_train, f_known)}
    return out


def uncertainty_signals(new: Path, models: dict, server, band: float) -> dict:
    """Per class, over every new crop: predicted share and uncertain share of the drawn area, as the mean over crops."""
    per_crop: dict[str, dict[str, list[float]]] = {name: {"area": [], "uncertain": []} for name in models}
    for path in list_images(new):
        rgba = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
        drawn = max(int((rgba[:, :, 3] > 0).sum()), 1)
        thresholds = {name: model.threshold for name, model in models.items()}
        masks = {}
        for label, delta in (("low", -band), ("mid", 0.0), ("high", +band)):
            for name, model in models.items():
                model.threshold = min(max(thresholds[name] + delta, 0.01), 0.99)
            masks[label] = score_singapore.stitched_masks(rgba, models, server, 0.0)
        for name, model in models.items():
            model.threshold = thresholds[name]
            per_crop[name]["area"].append(masks["mid"][name].sum() / drawn)
            per_crop[name]["uncertain"].append((masks["low"][name] & ~masks["high"][name]).sum() / drawn)
        print(f"[watch] {path.name}: " + "  ".join(f"{n} {per_crop[n]['area'][-1]:.1%}" for n in models), flush=True)
    return {name: {key: float(np.mean(values)) for key, values in rows.items()} | {"crops": len(rows["area"])}
            for name, rows in per_crop.items()}


def changes(now: dict, before: dict, prefix: str = "") -> dict:
    """{dotted name: now - before} for every number the two reports share."""
    out = {}
    for key, value in now.items():
        if isinstance(value, dict) and isinstance(before.get(key), dict):
            out |= changes(value, before[key], f"{prefix}{key}.")
        elif isinstance(value, (int, float)) and isinstance(before.get(key), (int, float)) and not isinstance(value, bool):
            out[f"{prefix}{key}"] = value - before[key]
    return out


def print_report(report: dict, previous: dict | None) -> None:
    img, delta = report["images"], changes(report, previous) if previous else {}
    show = lambda name, value, fmt=".2f": f"{value:{fmt}}" + (f"  ({delta[name]:+{fmt}} since last)" if name in delta else "")  # noqa: E731
    print(f"\nimages: {img['new_images']} new crops, {img['known_images']} known (under 100 images the scores are optimistic)")
    print(f"  shift new vs known production   {show('images.new_vs_known', img['new_vs_known'])}   (0 = looks the same)")
    if "new_vs_train" in img:
        print(f"  shift new vs training data      {show('images.new_vs_train', img['new_vs_train'])}")
        print(f"  shift known production vs train {show('images.known_vs_train', img['known_vs_train'])}   <- the reference for the line above")
    for number in largest_gaps(img["gaps_vs_known"], 3):
        print(f"    {number:7}{img['gaps_vs_known'][number]:+.2f}  new crops show {gap_in_words(number, img['gaps_vs_known'][number])}")
    if report.get("models"):
        print(f"\nmodels (share of the drawn area, mean over {next(iter(report['models'].values()))['crops']} crops, band ±{report['band']})")
        print(f"  {'class':12}{'predicted':>34}{'uncertain':>34}")
        for name, row in report["models"].items():
            print(f"  {name:12}{show(f'models.{name}.area', row['area'], '.1%'):>34}{show(f'models.{name}.uncertain', row['uncertain'], '.1%'):>34}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--new", required=True, type=Path, help="folder of the newest Chisel crops (RGBA PNG)")
    ap.add_argument("--known", type=Path, default=Path("data/singapore_raw"), help="the production crops we already know")
    ap.add_argument("--train", type=Path, default=Path("data/oem_416"), help="the training data (train/images); 'none' to skip")
    ap.add_argument("--models", type=Path, default=None, help="folder with <class>.onnx + info files; omit to skip the model signals")
    ap.add_argument("--band", type=float, default=0.2)
    ap.add_argument("--server", type=Path, default=score_singapore.DEFAULT_SERVER)
    ap.add_argument("--previous", type=Path, default=None, help="the --out of the last run")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    report = {"new": str(a.new), "band": a.band,
              "images": image_signals(a.new, a.known, None if str(a.train) == "none" else a.train)}
    if a.models:
        report["models"] = uncertainty_signals(a.new, score_singapore.find_models(a.models, None),
                                               score_singapore.load_server_code(a.server), a.band)
    print_report(report, json.loads(a.previous.read_text()) if a.previous else None)
    if a.out:
        a.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
