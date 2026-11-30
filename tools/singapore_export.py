"""Label Studio export -> a Singapore test set version (the layout tools/score_singapore.py reads).

  # Label Studio: project -> Export -> "JSON" (not JSON-MIN), save the file, then (the Label Studio venv has the RLE decoder):
  data/.ls_venv/bin/python tools/singapore_export.py --export export.json --version v1 [--out data/singapore_labelled/v1]

Writes, for every tile that has a SUBMITTED annotation (skipped / cancelled ones are left out, an annotation with no
brush at all means "none of the four classes in this tile" and counts):
  <out>/images/<tile>.png            the tile, copied from data/singapore/tiles
  <out>/masks/<class>/<tile>.png     0 / 255, one folder per class, a mask for EVERY class of every labelled tile
  <out>/manifest.json                version, classes, and per tile: crop, row, col (where it sits in its 2 km crop), type, area

A test set is never edited in place. New labelled tiles become a new version (v2 = a new folder), so a score from last
month and a score from today can still be compared on the same tiles (docs: the production-change loop).

Words used below:
  tile       a 640 px square cut from a 2 km Chisel crop; its place in the crop is (row, col) in data/singapore/tiles.csv
  RLE        the run-length text Label Studio stores a brush mask in
  version    the name of one frozen set of labelled tiles
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["road", "building", "water", "vegetation"]       # the labels of tools/singapore_labelstudio_setup.py
TILE_SIZE = 640


def decode_mask(rle, height: int, width: int) -> np.ndarray:
    """A Label Studio brush RLE -> (height, width) bool, True where the brush painted.
    Needs label-studio-sdk, which the Label Studio venv (data/.ls_venv) has."""
    try:
        from label_studio_sdk.converter.brush import decode_rle
    except ImportError:
        from label_studio_converter.brush import decode_rle     # older separate package
    return decode_rle(rle).reshape(height, width, 4)[:, :, 3] > 0


def submitted_annotation(task: dict) -> dict | None:
    """The newest annotation of the task that was submitted (not cancelled / skipped), or None."""
    done = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    return max(done, key=lambda a: a.get("updated_at") or a.get("created_at") or "") if done else None


def masks_of(annotation: dict, height: int, width: int) -> dict[str, np.ndarray]:
    """{class: bool mask}: every brush of that label, painted together. A class nobody painted is all False."""
    masks = {name: np.zeros((height, width), bool) for name in CLASSES}
    for result in annotation["result"]:
        if result.get("type") != "brushlabels":
            continue
        name = result["value"]["brushlabels"][0]
        if name not in masks:
            raise SystemExit(f"unknown label {name!r}; expected one of {CLASSES}")
        masks[name] |= decode_mask(result["value"]["rle"], result["original_height"], result["original_width"])
    return masks


def export(export_json: Path, data: Path, out: Path, version: str) -> dict:
    """Write one test set version from a Label Studio JSON export. Returns the manifest."""
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: a version is never edited in place, give a new --version / --out")
    place = {row["id"]: row for row in csv.DictReader(open(data / "tiles.csv"))}
    tasks = json.loads(export_json.read_text())

    tiles, skipped = {}, []
    for task in tasks:
        tile = task["data"]["tile"]
        annotation = submitted_annotation(task)
        if annotation is None:
            skipped.append(tile)
            continue
        image = cv2.imread(str(data / "tiles" / f"{tile}.png"))
        height, width = image.shape[:2]
        for name, mask in masks_of(annotation, height, width).items():
            (out / "masks" / name).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / "masks" / name / f"{tile}.png"), mask.astype(np.uint8) * 255)
        (out / "images").mkdir(parents=True, exist_ok=True)
        shutil.copy(data / "tiles" / f"{tile}.png", out / "images" / f"{tile}.png")
        row = place[tile]
        tiles[tile] = {"crop": row["crop"], "row": int(row["row"]), "col": int(row["col"]), "type": row["type"],
                       "area": row["area"], "size": [height, width], "version": version}

    manifest = {"version": version, "classes": CLASSES, "tile_size": TILE_SIZE, "tiles": tiles,
                "not_labelled": sorted(skipped), "source_export_sha256": hashlib.sha256(export_json.read_bytes()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[export] {len(tiles)} labelled tiles -> {out}  ({len(skipped)} tasks without a submitted annotation)")
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--export", required=True, type=Path, help="the Label Studio JSON export")
    ap.add_argument("--data", type=Path, default=Path("data/singapore"), help="folder with tiles/ and tiles.csv")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--out", type=Path, default=None, help="default: data/singapore_labelled/<version>")
    a = ap.parse_args()
    export(a.export, a.data, a.out or Path("data/singapore_labelled") / a.version, a.version)


if __name__ == "__main__":
    main()
