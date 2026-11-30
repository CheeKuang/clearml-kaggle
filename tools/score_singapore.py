"""Score ONNX models on the labelled Singapore tiles, through the Chisel server's own code path.

  .venv/bin/python tools/score_singapore.py --models <folder with <class>.onnx + <class>.onnx.json> \\
      [--test data/singapore_labelled/v1] [--crops data/singapore_raw] [--classes road,water] [--overlap 0.0] [--out score.json]

What it does, per 2 km crop that has labelled tiles (so the model sees what production sees, not a lone tile):
  1. the crop (RGBA) goes through the server's flow: alpha -> visible area, RGB -> BGR, then the server's own
     libs/slice_inference.slice_and_infer (1280 slices, black padding at the edges, stitching) and its own
     libs/postprocess_semantic, with the threshold from each model's info file <class>.onnx.json;
  2. the labelled 640 px tiles are cut back out of the stitched masks at their (row, col);
  3. only pixels inside the drawn area (alpha > 0) count.
IoU = summed intersection / summed union over ALL tiles (never a mean of per-tile IoU); precision, recall and F1 the same way.
Reported overall and per group (version, area type), so "better on the new tiles, worse on the old ones" cannot hide.

The server's code is imported READ-ONLY from --server (default: the local simulation) and never written to.
--overlap is the server's SLICE_OVERLAP_FACTOR (0.0 = as deployed): try 0.1 to see what overlapping slices would change.

Words used below:
  crop     a 2 km circular Chisel image (RGBA, about 3350 px at 0.597 m/px); pixels outside the circle have alpha 0
  tile     a labelled 640 px square cut from a crop (tools/singapore_export.py)
  slice    a 1280 px piece of a crop that the server feeds to a model
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import logging
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

DEFAULT_SERVER = Path.home() / "Desktop" / "chisel - sitmulate " / "lectern-models" / "Chisel"
SLICE_SIZE = 1280                         # the server's INPUT_SIZE / SLICE_SIZE
WORKERS = 2                               # the server's THREAD_POOL_SIZE
EPS = 1e-8


def load_server_code(server_dir: Path):
    """(slice_and_infer, postprocess_semantic_masks) of the Chisel server, imported without writing anything there."""
    if not (server_dir / "libs" / "slice_inference.py").exists():
        raise SystemExit(f"no Chisel server code under {server_dir} (pass --server)")
    sys.dont_write_bytecode = True                        # no __pycache__ inside the server folder
    sys.path.insert(0, str(server_dir))
    from libs.postprocess_semantic import postprocess_semantic_masks
    from libs.slice_inference import slice_and_infer
    return slice_and_infer, postprocess_semantic_masks


class Model:
    """One ONNX file loaded the way the server loads it (session options of server.py ONNXModel) with its info-file threshold."""

    def __init__(self, path: Path):
        options = ort.SessionOptions()
        options.enable_mem_pattern, options.enable_cpu_mem_arena = True, False
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads, options.inter_op_num_threads = 2, 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.outputs = [o.name for o in self.session.get_outputs()]
        info_path = Path(str(path) + ".json")
        self.threshold = json.loads(info_path.read_text()).get("threshold") if info_path.exists() else None
        if self.threshold is None:
            raise SystemExit(f"{info_path} is missing or has no threshold: the server would refuse this model")
        self.lock = threading.Lock()

    def predict(self, tensor):
        with self.lock:                                   # one run at a time per model, like the server
            return self.session.run(self.outputs, {self.input: tensor})


def find_models(folder: Path, classes: list[str] | None) -> dict[str, Model]:
    files = sorted(folder.glob("*.onnx")) if folder.is_dir() else [folder]
    models = {f.stem: Model(f) for f in files if not classes or f.stem in classes}
    if not models:
        raise SystemExit(f"no model files for {classes or 'any class'} in {folder}")
    return models


def stitched_masks(rgba: np.ndarray, models: dict[str, Model], server, overlap: float) -> dict[str, np.ndarray]:
    """{class: (H, W) bool}: what the server would answer for this crop (before colouring), inside the drawn area."""
    slice_and_infer, postprocess = server
    visible = rgba[:, :, 3] > 0
    bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)

    def predict(category, tensor, shape, ratio, pad, input_size, confidence, use_bbox_cropping):
        """The server's _predict_single_model for a semantic model."""
        model = models[category]
        mask = postprocess(model.predict(tensor), shape, ratio, pad, input_size=input_size, conf_threshold=model.threshold)
        return category, mask

    settings = {name: {"input_size": SLICE_SIZE, "confidence": 0.5, "use_bbox_cropping": False} for name in models}
    with cf.ThreadPoolExecutor(WORKERS) as pool:
        raw = slice_and_infer(bgr, SLICE_SIZE, SLICE_SIZE, overlap, list(models), settings, predict, pool, 600,
                              logging.getLogger("score_singapore"), pad_edges=True,
                              max_inflight=max(WORKERS * 2, len(models)))
    return {name: (raw[name] > 0) & visible for name in models}


def tile_counts(pred: np.ndarray, truth: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """tp, fp, fn over the pixels inside the drawn area."""
    pred, truth = pred & visible, truth & visible
    return np.array([(pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth).sum()], dtype=np.int64)


def scores(counts: np.ndarray) -> dict:
    """IoU, precision, recall, F1 from summed counts. A class that is neither labelled nor predicted anywhere (tp = fp = fn
    = 0) has no score: None, shown as n/a, because 0.000 would read as "the model failed"."""
    tp, fp, fn = (float(x) for x in counts)
    if tp + fp + fn == 0:
        return {"iou": None, "precision": None, "recall": None, "f1": None, "tp": 0, "fp": 0, "fn": 0}
    return {"iou": tp / (tp + fp + fn + EPS), "precision": tp / (tp + fp + EPS), "recall": tp / (tp + fn + EPS),
            "f1": 2 * tp / (2 * tp + fp + fn + EPS), "tp": int(tp), "fp": int(fp), "fn": int(fn)}


def score(models: dict[str, Model], test: Path, crops: Path, server, overlap: float = 0.0) -> dict:
    """The result dict: per class `overall` and `groups` ("version: v1", "type: cbd", ...), with the model thresholds used."""
    manifest = json.loads((test / "manifest.json").read_text())
    by_crop: dict[str, list[str]] = {}
    for tile, info in manifest["tiles"].items():
        by_crop.setdefault(info["crop"], []).append(tile)

    totals: dict[tuple[str, str], np.ndarray] = {}         # (class, group) -> tp, fp, fn
    for crop_name, tile_ids in sorted(by_crop.items()):
        rgba = cv2.cvtColor(cv2.imread(str(crops / crop_name), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
        predicted = stitched_masks(rgba, models, server, overlap)
        print(f"[score] {crop_name}: {len(tile_ids)} labelled tiles", flush=True)
        for tile in tile_ids:
            info = manifest["tiles"][tile]
            r, c, (h, w) = info["row"], info["col"], info["size"]
            image = cv2.cvtColor(cv2.imread(str(test / "images" / f"{tile}.png")), cv2.COLOR_BGR2RGB)
            if not np.array_equal(image, rgba[r:r + h, c:c + w, :3]):
                raise SystemExit(f"tile {tile} is not the cutout of {crop_name} at ({r}, {c}): wrong --crops folder?")
            visible = rgba[r:r + h, c:c + w, 3] > 0
            for name in models:
                truth = cv2.imread(str(test / "masks" / name / f"{tile}.png"), 0) > 0
                counts = tile_counts(predicted[name][r:r + h, c:c + w], truth, visible)
                for group in ("overall", f"version: {info['version']}", f"type: {info['type']}"):
                    totals[name, group] = totals.get((name, group), np.zeros(3, np.int64)) + counts

    result = {"test": str(test), "version": manifest["version"], "tiles": len(manifest["tiles"]), "overlap": overlap,
              "thresholds": {name: m.threshold for name, m in models.items()}, "classes": {}}
    for (name, group), counts in sorted(totals.items()):
        result["classes"].setdefault(name, {})[group] = scores(counts)
    return result


def print_table(result: dict) -> None:
    print(f"\ntest set {result['version']}: {result['tiles']} tiles, overlap {result['overlap']}")
    print(f"{'class':12}{'threshold':>10}{'IoU':>8}{'precision':>11}{'recall':>8}   groups (IoU)")
    for name, groups in result["classes"].items():
        o = groups["overall"]
        show = lambda x: "n/a" if x is None else f"{x:.3f}"        # noqa: E731
        extra = "  ".join(f"{g.split(': ')[1]} {show(s['iou'])}" for g, s in groups.items() if g != "overall")
        print(f"{name:12}{result['thresholds'][name]:>10.2f}{show(o['iou']):>8}{show(o['precision']):>11}{show(o['recall']):>8}   {extra}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", required=True, type=Path, help="folder with <class>.onnx + <class>.onnx.json (or one file)")
    ap.add_argument("--test", type=Path, default=Path("data/singapore_labelled/v1"))
    ap.add_argument("--crops", type=Path, default=Path("data/singapore_raw"))
    ap.add_argument("--classes", default=None, help="comma separated; default: every model in --models")
    ap.add_argument("--overlap", type=float, default=0.0, help="the server's SLICE_OVERLAP_FACTOR")
    ap.add_argument("--server", type=Path, default=DEFAULT_SERVER, help="the Chisel server folder (read only)")
    ap.add_argument("--out", type=Path, default=None, help="write the result json here")
    a = ap.parse_args()
    models = find_models(a.models, a.classes.split(",") if a.classes else None)
    result = score(models, a.test, a.crops, load_server_code(a.server), a.overlap)
    print_table(result)
    if a.out:
        a.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
