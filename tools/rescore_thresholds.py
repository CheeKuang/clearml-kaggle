"""Re-score ONE exported ONNX file at many thresholds, the way the Chisel server runs it. No training, no ClearML.

  python tools/rescore_thresholds.py data/candidates/water_aug_ft/water.onnx --data oem_water --tiles 150 --start 0.05 --stop 0.60
  python tools/rescore_thresholds.py data/candidates/water_aug_ft/water.onnx --data oem_water --tiles 32 --start 0.30 --stop 0.30
      (32 tiles at the info file's threshold: reproduces the server_path_iou that the training run wrote into the info file)

Why: the threshold in the info file is the best one the training sweep tried (conf/config.yaml sweep.thresholds, 0.30 to 0.90).
When it sits on the EDGE of that range (water: 0.30), the real best may lie outside it, and only a wider range can tell.

What main() does, in order:
  1. Read the info file next to the .onnx, and the config of the class (--data).
  2. Pick --tiles random tiles of the split (the same tiles for the same --seed).
  3. For each tile: run the model ONCE, as the server does for a piece of a large image (native scale, the rest of the
     1280 x 1280 tile filled with 0), then count tp / fp / fn for EVERY threshold from that one output.
  4. Print IoU, precision, recall and F1 per threshold; mark the best one and the info file's.

Words used below:
  threshold   the probability above which a pixel counts as the class (the server reads it from the info file)
  native      a tile at its own scale, as the server sees a piece of a large image (97 % of Chisel crops are > 1280 px)
  tp/fp/fn    true positive (marked, right), false positive (marked, wrong), false negative (missed)
  IoU         tp / (tp + fp + fn), from counts summed over ALL tiles (never a mean of per-tile IoU)
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.tiles import TileDataset  # noqa: E402
from src.export_onnx import SERVER_INPUT_SIZE, _as_model_input, compose_config, to_native_tile  # noqa: E402

EPS = 1e-8
PROGRESS_EVERY = 25                          # print a progress line every this many tiles
THRESHOLD_DECIMALS = 4                       # thresholds are compared after rounding, so 0.30000000000000004 == 0.3


def thresholds_from(start: float, stop: float, step: float) -> np.ndarray:
    """start, start + step ... stop (inclusive), as the sweep builds them in src/training/sweep.py."""
    return np.arange(start, stop + 1e-9, step).round(THRESHOLD_DECIMALS)


def count_per_threshold(probs: np.ndarray, truth: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """(thresholds, 3): tp, fp, fn of ONE tile for every threshold. `probs` is (H, W) in 0..1, `truth` is (H, W) bool."""
    marked = probs[None] > thresholds[:, None, None]                    # (thresholds, H, W)
    tp = (marked & truth).sum((1, 2))
    fp = (marked & ~truth).sum((1, 2))
    fn = (~marked & truth).sum((1, 2))
    return np.stack([tp, fp, fn], -1)


def run_tiles(session, ds, thresholds: np.ndarray) -> np.ndarray:
    """Run the model once per tile, and add up the counts of every threshold. Returns (thresholds, 3)."""
    counts = np.zeros((len(thresholds), 3))
    start = time.time()
    for i in range(len(ds)):
        img = np.rint(ds.image(i).transpose(1, 2, 0) * 255).astype(np.uint8)    # back to the tile the server receives
        truth = ds.mask(i)[0] > 0.5
        x = _as_model_input(to_native_tile(img, SERVER_INPUT_SIZE))
        probs = session.run(["probs"], {"images": x})[0][0, 0][:img.shape[0], :img.shape[1]]
        counts += count_per_threshold(probs, truth, thresholds)
        if (i + 1) % PROGRESS_EVERY == 0 or i + 1 == len(ds):
            print(f"  {i + 1}/{len(ds)} tiles, {time.time() - start:.0f} s", flush=True)
    return counts


def scores(counts: np.ndarray) -> dict[str, np.ndarray]:
    """IoU, precision, recall and F1 for every threshold, from the summed counts."""
    tp, fp, fn = counts.T
    return {"iou": tp / (tp + fp + fn + EPS), "precision": tp / (tp + fp + EPS), "recall": tp / (tp + fn + EPS),
            "f1": 2 * tp / (2 * tp + fp + fn + EPS)}


def print_table(thresholds: np.ndarray, table: dict[str, np.ndarray], info_threshold: float) -> int:
    """One line per threshold. Returns the index of the best IoU (the first one on a tie, as the sweep does)."""
    best = int(np.argmax(table["iou"]))
    print(f"\n{'threshold':>9} {'IoU':>7} {'precision':>10} {'recall':>8} {'F1':>7}")
    for i, threshold in enumerate(thresholds):
        notes = (" <- best" if i == best else "") + (" <- info file" if round(info_threshold, THRESHOLD_DECIMALS) == threshold else "")
        print(f"{threshold:9.2f} {table['iou'][i]:7.4f} {table['precision'][i]:10.4f} {table['recall'][i]:8.4f} "
              f"{table['f1'][i]:7.4f}{notes}")
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("onnx", help="the exported .onnx (its .onnx.json info file must sit next to it)")
    ap.add_argument("--data", required=True, help="data config of the class, e.g. oem_water, oem_vegetation_tree")
    ap.add_argument("--root", default="data/oem_416", help="prepared dataset: <root>/<split>/{images,masks}")
    ap.add_argument("--split", default="val")
    ap.add_argument("--tiles", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42, help="42 = the seed the training run used for its server-path check")
    ap.add_argument("--start", type=float, default=0.05)
    ap.add_argument("--stop", type=float, default=0.60)
    ap.add_argument("--step", type=float, default=0.05)
    a = ap.parse_args()

    # 1. the info file and the class config
    onnx_path = Path(a.onnx)
    info = json.loads(onnx_path.with_suffix(".onnx.json").read_text())
    cfg = compose_config([f"data={a.data}", "clearml.enabled=false"])

    # 2. the tiles
    ds = TileDataset(Path(a.root), cfg.data.splits[a.split], cfg, limit=a.tiles, seed=a.seed)
    thresholds = thresholds_from(a.start, a.stop, a.step)
    print(f"{onnx_path.name}: {info['architecture']}, info-file threshold {info['threshold']}; "
          f"{len(ds)} {a.split} tiles, {len(thresholds)} thresholds {thresholds[0]}..{thresholds[-1]}", flush=True)

    # 3. the model, once per tile
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    counts = run_tiles(session, ds, thresholds)

    # 4. the table
    best = print_table(thresholds, scores(counts), info["threshold"])
    if best in (0, len(thresholds) - 1) and len(thresholds) > 1:
        side = "lowest" if best == 0 else "highest"
        print(f"\nWARNING: the best threshold is the {side} one tried ({thresholds[best]}): widen --start / --stop.")


if __name__ == "__main__":
    main()
