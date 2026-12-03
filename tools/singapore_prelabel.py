"""Cut Singapore test tiles out of the exported Chisel crops and pre-label them with the deployed flex models.

  python tools/singapore_prelabel.py [--raw data/singapore_raw] [--out data/singapore] [--models ~/Desktop/chisel_new/chisel-oem-flex/models_flex]

For each crop (RGBA PNG, transparent outside the drawn circle):
  1. slice it into 1280 px pieces at NATIVE scale (pad 0), as the server does with a large image, and run the four deployed
     ONNX models at their own info-file thresholds -> a full-size binary mask per class;
  2. pick TILE px squares that lie completely inside the opaque area (a fixed number per crop, by crop type);
  3. save the tile and the cut-out pre-label masks.
Outputs under --out:  tiles/<id>.png, prelabel/<class>/<id>.png (0/255), tiles.csv (id, crop, type, area, row, col, scratch).
`scratch=1` tiles (about 15) get NO pre-label in the labelling project: they are labelled from nothing, to check that the pre-labels
did not bias the labels."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

CLASSES = ["road", "building", "water", "vegetation"]
SLICE, TILE = 1280, 640
PER_CROP = {"hdb": 6, "cbd": 6, "industrial": 6, "forest": 6, "landed": 6, "water": 9}   # water has only two crops
N_SCRATCH = 15


def load_models(models_dir: Path) -> dict:
    out = {}
    for c in CLASSES:
        f = models_dir / f"{c}.onnx"
        thr = json.loads(Path(str(f) + ".json").read_text())["threshold"]
        out[c] = (ort.InferenceSession(str(f), providers=["CPUExecutionProvider"]), thr)
    return out


def predict_full(rgb: np.ndarray, models: dict) -> dict[str, np.ndarray]:
    """Binary masks for the whole crop, from 1280 px slices at native scale (pad 0), no overlap: the server's slicing."""
    h, w = rgb.shape[:2]
    masks = {c: np.zeros((h, w), bool) for c in CLASSES}
    for y in range(0, h, SLICE):
        for x in range(0, w, SLICE):
            piece = rgb[y:y + SLICE, x:x + SLICE]
            ph, pw = piece.shape[:2]
            canvas = np.zeros((SLICE, SLICE, 3), np.uint8)
            canvas[:ph, :pw] = piece
            inp = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
            for c, (sess, thr) in models.items():
                probs = sess.run(["probs"], {"images": inp})[0]
                masks[c][y:y + ph, x:x + pw] = probs[0, 0][:ph, :pw] > thr
    return masks


def candidate_tiles(opaque: np.ndarray) -> list[tuple[int, int]]:
    """Top-left corners on a TILE grid whose whole square is opaque."""
    h, w = opaque.shape
    return [(y, x) for y in range(0, h - TILE + 1, TILE) for x in range(0, w - TILE + 1, TILE)
            if opaque[y:y + TILE, x:x + TILE].all()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/singapore_raw")
    ap.add_argument("--out", default="data/singapore")
    ap.add_argument("--models", default=str(Path.home() / "Desktop/chisel_new/chisel-oem-flex/models_flex"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    for d in ["tiles", *[f"prelabel/{c}" for c in CLASSES]]:
        (out / d).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    models = load_models(Path(a.models))
    rows = []
    for m in csv.DictReader(open(raw / "manifest.csv")):
        name = m["file"][:-4]
        rgba = cv2.cvtColor(cv2.imread(str(raw / m["file"]), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
        opaque = rgba[..., 3] > 0
        rgb = np.where(opaque[..., None], rgba[..., :3], 0).astype(np.uint8)
        cands = candidate_tiles(opaque)
        n = min(PER_CROP[m["type"]], len(cands))
        pick = [cands[i] for i in rng.choice(len(cands), n, replace=False)]
        masks = predict_full(rgb, models)
        print(f"{name}: {len(cands)} usable tile positions, {n} picked", flush=True)
        for (y, x) in pick:
            tid = f"{name}_r{y // TILE}c{x // TILE}"
            cv2.imwrite(str(out / "tiles" / f"{tid}.png"), cv2.cvtColor(rgb[y:y + TILE, x:x + TILE], cv2.COLOR_RGB2BGR))
            for c in CLASSES:
                cv2.imwrite(str(out / "prelabel" / c / f"{tid}.png"), masks[c][y:y + TILE, x:x + TILE].astype(np.uint8) * 255)
            rows.append({"id": tid, "crop": m["file"], "type": m["type"], "area": m["area"], "row": y, "col": x, "scratch": 0})
    for i in rng.choice(len(rows), min(N_SCRATCH, len(rows)), replace=False):   # these get no pre-label in the labelling project
        rows[i]["scratch"] = 1
    with open(out / "tiles.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    by_type = {}
    for r in rows:
        by_type[r["type"]] = by_type.get(r["type"], 0) + 1
    print(f"{len(rows)} tiles ({sum(r['scratch'] for r in rows)} scratch):", by_type)


if __name__ == "__main__":
    main()
