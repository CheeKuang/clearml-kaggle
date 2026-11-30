## Summary

The Chisel model server (`lectern-models/Chisel`) now serves **semantic segmentation models** (Unet with a
ResNet-34 encoder, one model per class) instead of the YOLO segmentation models. The server still loads one ONNX
file per class, but post-processes the output differently.

| | |
|---|---|
| Repository | `lectern-models`, folder `Chisel/` |
| Branch | `feature/semantic-models` (from `feature/update-model-threshold-ck`), **not committed, not pushed** |
| Date | 2026-10-30 |
| Code edited | `Chisel/server.py` only (+25 / -9 lines) |
| Code added | `Chisel/libs/postprocess_semantic.py` (new, 39 lines) |
| Models replaced | `Chisel/models/{building,road,water,vegetation}.onnx` (git-ignored) |
| Files added next to the models | `Chisel/models/{building,road,water,vegetation}.onnx.json` (git-ignored) |
| Dependencies | none added (`pyproject.toml` and `poetry.lock` unchanged) |
| Old models | backed up to `~/Desktop/chisel_yolo_backup/` with `SHA256SUMS` |

Nothing else in `lectern-models` was touched: `libs/preprocess.py`, `libs/postprocess.py`,
`libs/slice_inference.py`, `libs/mask_processor.py`, `Dockerfile`, `docker-compose.yaml`, `manifests/` and the request
and response format are unchanged.

## Why the server needed a change

A YOLO model returns boxes, class scores and mask coefficients (`output0`, `output1`), and
`postprocess_yolo_masks` turns them into a mask. A semantic model returns a **probability per pixel**:

| | YOLO (before) | Semantic (now) |
|---|---|---|
| Input | `images` (1, 3, 1280, 1280), RGB / 255, letterboxed, pad 114 | the same |
| Output | `output0` (1, 37, N) and `output1` (1, 32, 320, 320) | `probs` (1, 1, 1280, 1280), sigmoid probabilities |
| Threshold | `confidence` in `MODEL_SETTINGS` | `threshold` in `<model>.onnx.json`, chosen on validation data |

Without the change the server would still start, but `postprocess_yolo_masks` cannot read `probs`: every category
would fail and come back as an empty mask. The input side is identical, so `preprocess.py` and the slicing logic
stay as they are.

## Change 1: `server.py`

Three edits. A model **with** an info file `.onnx.json` uses the new post-processing and the info file's threshold; a
model **without** one takes exactly the old YOLO path. Restoring a YOLO file (without a `.json`) therefore restores
the old behaviour without touching the code.

```diff
@@ -19,6 +19,7 @@ from dotenv import load_dotenv
 from libs.mask_processor import MaskProcessor
 from libs.preprocess import preprocess_image
 from libs.postprocess import postprocess_yolo_masks
+from libs.postprocess_semantic import postprocess_semantic_masks
 from libs.slice_inference import slice_and_infer

@@ -89,6 +90,14 @@ class ONNXModel:
         self.output_names = None
         self._lock = threading.Lock()
         self.logger = logging.getLogger(__name__)
+        # semantic models come with a <name>.onnx.json sidecar that holds their threshold (best at TTA "none")
+        self.threshold = None
+        sidecar = model_path + ".json"
+        if os.path.exists(sidecar):
+            with open(sidecar) as f:
+                self.threshold = json.load(f).get("threshold")
+            if self.threshold is None:
+                raise ValueError(f"{sidecar} has no threshold")
         self._setup_session()

@@ -245,15 +254,22 @@ class ChiselAPI(ls.LitAPI):
             if not outputs:
                 return category, None

-            mask = postprocess_yolo_masks(
-                outputs,
-                original_shape,
-                ratio,
-                pad,
-                input_size=input_size,
-                conf_threshold=confidence,
-                use_bbox_cropping=use_bbox_cropping,
-            )
+            model = self.models[category]
+            if model.threshold is not None:        # semantic model: its own sidecar threshold, not the YOLO confidence
+                mask = postprocess_semantic_masks(
+                    outputs, original_shape, ratio, pad,
+                    input_size=input_size, conf_threshold=model.threshold,
+                )
+            else:
+                mask = postprocess_yolo_masks(
+                    outputs,
+                    original_shape,
+                    ratio,
+                    pad,
+                    input_size=input_size,
+                    conf_threshold=confidence,
+                    use_bbox_cropping=use_bbox_cropping,
+                )
             return category, mask
```

An info file without a `threshold` stops the server at start-up with a clear error, instead of serving with a guessed
threshold.

## Change 2: new file `libs/postprocess_semantic.py`

A drop-in for `postprocess_yolo_masks`: **same arguments, same return value** (a `uint8` mask, 0 or 255, in the
shape of the tile). It undoes the letterbox exactly as the YOLO path does, so slicing, alpha masking,
winner-take-all in `MaskProcessor`, colouring and area calculation work unchanged. `use_bbox_cropping` is accepted and
ignored (a semantic model has no boxes).

```python
def postprocess_semantic_masks(
    outputs: List[np.ndarray],
    original_shape: Tuple[int, int],
    ratio: float,
    pad: Tuple[float, float],
    input_size: int = 1280,
    conf_threshold: float = 0.5,
    use_bbox_cropping: bool = False,
) -> Optional[np.ndarray]:
    if not outputs or outputs[0].size == 0:
        return None
    probs = outputs[0][0, 0]                                   # (S, S): first (only) class channel

    dw, dh = pad
    top, left = max(0, int(round(dh - 0.1))), max(0, int(round(dw - 0.1)))
    bottom = min(input_size, top + int(round(original_shape[0] * ratio)))
    right = min(input_size, left + int(round(original_shape[1] * ratio)))

    tile = cv2.resize(probs[top:bottom, left:right], (original_shape[1], original_shape[0]),
                      interpolation=cv2.INTER_LINEAR)
    return (tile > conf_threshold).astype(np.uint8) * 255
```

Steps: drop the letterbox padding, resize the probabilities back to the tile size, compare with the threshold.

## Change 3: the model files

Same file names, so `MODEL_SETTINGS` (and the `chisel-jpe-model-config` ConfigMap, if it sets them) needs no change.

| Class | Before (YOLO) | Now (semantic) | Threshold |
|---|---|---|---|
| building | 28.7 MB | 24.6 MB | 0.70 |
| road | 28.8 MB | 24.6 MB | 0.70 |
| water | 111.8 MB | 24.6 MB | 0.70 |
| vegetation | 29.1 MB | 24.6 MB | 0.40 |

The new files are Unet / ResNet-34, ONNX opset 17, IR version 8, with weights stored as int8 by the same shrink code as
`chisel-pipeline-convert` (`libs/train_validate_deploy/shrink.py`, method `integer_weights`; the output was checked to
be byte-identical). Each was trained for **1 epoch** on LoveDA by the ClearML pipeline.

### The info file `<class>.onnx.json`

The server reads only `threshold`. The other fields trace the file back to the run that produced it:

```json
{
  "classes": ["road"],
  "input_size": 1280,
  "input": "RGB float32 0..1 letterboxed, pad 114",
  "output": "sigmoid probabilities (1, C, S, S)",
  "tta": "none",
  "threshold": 0.7,
  "architecture": "Unet/resnet34",
  "opset": 17,
  "source": {
    "task_id": "c4095fb67fe54431b561e00a70568a6e",
    "task_url": "https://app.clear.ml/projects/62419459d21e4f0e9491dd5bbdf4a1b6/tasks/c4095fb67fe54431b561e00a70568a6e/output/log",
    "commit": "538d1718eb0ee73bc81361fb220c54e599bd711f",
    "uncommitted_changes": false
  },
  "files": {
    "onnx":        {"file": "road.onnx",        "sha256": "040b7c07...", "bytes": 97739513},
    "onnx_shrunk": {"file": "shrunk/road.onnx", "sha256": "65a88ceb...", "bytes": 24623542}
  },
  "server_path_iou": {"tiles": 32, "onnx_iou": 0.4583, "onnx_shrunk_iou": 0.4598, "onnx_shrunk_iou_drop": -0.0015}
}
```

`files.onnx_shrunk.sha256` is the sha256 of the file deployed as `models/<class>.onnx`.

| Class | ClearML train Task | sha256 of the deployed `.onnx` |
|---|---|---|
| building | `c2c1dc76f8a944e0bbbd7207bac92b5d` | `4eb0f9c46e43988ed1ab15ca7e1d4aca4f7b5015d7490734d05c29cf15c05641` |
| road | `c4095fb67fe54431b561e00a70568a6e` | `65a88cebd6530393bfb47b129a449bcd37d93c227f281908a3923e8e14735c89` |
| water | `a47a4cb7235641bbbdd62f0899bb4463` | `9f329c216e876d78c6764ac10efe8914ba57491785cbb230dfcfae8bf7064f21` |
| vegetation | `eb08dabfa4c2438f855c9051a956d5c0` | `31794474639c709d434ba11a100f9c4616bfcf17526f2379a6207c8c82a28350` |

All four come from pipeline run `1df9efde769f4697952ad6467bd91cc8`, code commit `538d171` of
`CheeKuang/clearml-kaggle` (branch `refactor/layout`).

## What was verified

| Check | Result |
|---|---|
| Patch applies to the current `server.py` | `git apply --check` clean |
| Deployed files are the trained files | sha256 of each `models/<class>.onnx` equals its info file and its ClearML Task |
| Shrinking does not hurt | IoU through the server's pre/post-processing on 32 validation tiles, full vs shrunk model: building 0.487 / 0.483, road 0.458 / 0.460, water 0.628 / 0.629, vegetation 0.615 / 0.614 |
| All four models fit the container together | `serve_gate_post`: peak memory 1.93 GiB (limit then assumed to be 8 GiB; the production pod's memory request is 16 GiB), 7.7 s per 1280 x 1280 request for all four models, 3.8 CPU cores busy; passed |
| The real server works | `server.py` with the locked package versions from `poetry.lock` (litserve 0.2.17, onnxruntime 1.28.0, opencv 4.13.0.92): four LoveDA tiles of 1024 x 1024 returned HTTP 200 in about 4.6 s each with all four masks plus `open`; a 2048 x 2048 image (slicing path) returned HTTP 200 in 18 s; no errors in the server log |
| Letterbox geometry | `tests/test_postprocess_semantic.py` (pipeline repo) runs the server's own `preprocess.py` and gets the original mask back (IoU 1.000) |
| Backup of the YOLO models | `shasum -c SHA256SUMS` in `~/Desktop/chisel_yolo_backup/`: all four OK |

The server tests ran on a Mac, not inside the production image; the memory and latency figures come from a Kaggle
machine without the production CPU and memory limits.

## Things to know before shipping

- **These are 1-epoch models.** They prove the end-to-end path, not production quality (validation IoU 0.44 to 0.59).
  Retrain with more epochs before relying on the results; the server change itself does not need to change again.
- **`confidence` and `use_bbox_cropping` in `MODEL_SETTINGS` are ignored** for models with an info file. They stay in
  place for the YOLO fallback.
- **The Docker image must contain the `.onnx.json` files.** The `Dockerfile` copies the whole `models/` folder, so
  this happens automatically; a deployment that copies only `*.onnx` would fall back to the YOLO path and fail.
- **Do not put backups inside `models/`**: everything in it is copied into the image.
- **Thresholds:** three classes chose 0.70, the top of the range searched during training; a future run should search
  a wider range.

## How to roll back

```bash
cd "lectern-models/Chisel"
git checkout server.py
rm libs/postprocess_semantic.py
rm models/*.onnx.json
cp ~/Desktop/chisel_yolo_backup/*.onnx models/
(cd models && shasum -a 256 -c ~/Desktop/chisel_yolo_backup/SHA256SUMS)
```

Restoring only the YOLO `.onnx` files and deleting the `.onnx.json` files is also enough: the patched `server.py`
then takes the YOLO path for every model.
