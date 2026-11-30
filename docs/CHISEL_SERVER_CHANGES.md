# Chisel server: YOLO before, semantic models now, and how to move to SegFormer

## 1. The short version

The Chisel model server (`lectern-models/Chisel`) used to run **YOLO segmentation models**. It now runs **semantic
segmentation models** (a U-shaped network that gives a probability for every pixel). Only **one existing file was edited**
(`server.py`, +25 / -9 lines) and **one file was added** (`libs/postprocess_semantic.py`, 39 lines). The request and the
response of the server are the same, so the rest of the Chisel app does not notice.

| | |
|---|---|
| Repository and folder | `lectern-models`, `Chisel/` |
| Branch | `feature/semantic-models` (not committed, not pushed) |
| Edited | `server.py` |
| Added | `libs/postprocess_semantic.py` |
| New files next to each model | `models/<class>.onnx.json` (holds the threshold) |
| New packages | none |
| Old YOLO models | backed up in `~/Desktop/chisel_yolo_backup/` with checksums |

Moving to **SegFormer** needs **no further server code change**: a SegFormer ONNX file has the same input and output as
the Unet one. Only the model files change (section 5).

## 2. Before and after, side by side

| | YOLO (before) | Semantic (now) |
|---|---|---|
| What the model predicts | boxes, a score per box, and mask coefficients | one probability (0 to 1) for every pixel |
| ONNX outputs | `output0` (1, 37, N) and `output1` (1, 32, 320, 320) | `probs` (1, 1, 1280, 1280) |
| ONNX input | `images` (1, 3, 1280, 1280): RGB / 255, letterboxed, pad 114 | the same |
| How a mask is made | `postprocess_yolo_masks`: boxes, then masks from coefficients | `postprocess_semantic_masks`: drop the padding, resize, compare with a threshold |
| Where the threshold lives | `confidence` in `MODEL_SETTINGS` (in `server.py`, or the environment) | `threshold` in `<class>.onnx.json` next to the model, chosen on validation data |
| Model file size | 28.7 / 28.8 / 111.8 / 29.1 MB (building / road / water / vegetation) | about 24.6 MB each (Unet, ResNet-34, int8 weights) |
| Training | a separate YOLO workflow | the ClearML pipeline in this repository |

**What did not change:** the input side (`libs/preprocess.py`), cutting large images into 1280 px pieces
(`libs/slice_inference.py`), the alpha mask, choosing one class per pixel, the colours, the area calculation, the
Dockerfile, and the request and response format.

## 3. Where the code changed

### 3.1 `server.py`: three edits

| Edit | Line | What it does |
|---|---|---|
| import | 22 | `from libs.postprocess_semantic import postprocess_semantic_masks` |
| read the info file | 93 to 100 | when a model has a `<model>.onnx.json`, read its `threshold`. An info file without a threshold stops the server at start-up with an error |
| choose the post-processing | 258 to 271 | a model **with** a threshold uses the new function; a model **without** one takes the old YOLO path |

```python
# 93-100, in ONNXModel.__init__
self.threshold = None
sidecar = model_path + ".json"
if os.path.exists(sidecar):
    with open(sidecar) as f:
        self.threshold = json.load(f).get("threshold")
    if self.threshold is None:
        raise ValueError(f"{sidecar} has no threshold")

# 258-271, where the mask is made
model = self.models[category]
if model.threshold is not None:        # semantic model: its own sidecar threshold
    mask = postprocess_semantic_masks(outputs, original_shape, ratio, pad,
                                      input_size=input_size, conf_threshold=model.threshold)
else:                                  # YOLO model: exactly as before
    mask = postprocess_yolo_masks(outputs, original_shape, ratio, pad, input_size=input_size,
                                  conf_threshold=confidence, use_bbox_cropping=use_bbox_cropping)
```

Because of the `if`, **putting a YOLO file back (without its `.json`) restores the old behaviour with no code change.**

### 3.2 `libs/postprocess_semantic.py`: new, 39 lines

A drop-in for `postprocess_yolo_masks`: the same arguments and the same return value (a `uint8` mask of 0 or 255 in
the shape of the tile). The core of it:

```python
probs = outputs[0][0, 0]                         # (1280, 1280) probabilities
# cut away the letterbox padding, exactly as the YOLO path does
tile = cv2.resize(probs[top:bottom, left:right], (original_w, original_h), interpolation=cv2.INTER_LINEAR)
return (tile > conf_threshold).astype(np.uint8) * 255
```

### 3.3 The model files

Same file names (`building.onnx`, `road.onnx`, `water.onnx`, `vegetation.onnx`), so `MODEL_SETTINGS` needs no change.
Each now has an info file. The server reads only `threshold`; the other fields say which training run made the file:

```json
{"classes": ["road"], "threshold": 0.7, "architecture": "Unet/resnet34", "tta": "none",
 "source": {"task_id": "...", "commit": "..."}, "files": {"onnx_shrunk": {"sha256": "..."}}}
```

## 4. Three generations of models exist, so be careful which one you mean

| | Model | Trained | Where it is |
|---|---|---|---|
| 1 | YOLO | before | backed up in `~/Desktop/chisel_yolo_backup/` |
| 2 | Unet / ResNet-34, **1 epoch**, LoveDA data | 2026-10-30 | in the production server folder; in the test folder as `models_old` |
| 3 | Unet / ResNet-34, **30 epochs**, OpenEarthMap data (at 0.6 m per pixel, like production) | 2026-11-11 | `chisel-oem-test/models_new`. **Not deployed.** |

Generation 2 proves that the path works end to end. It is not production quality (validation IoU 0.44 to 0.59). Generation
3 is the better one (IoU 0.61 road, 0.80 building) and is what the test copy of the app uses. A copy of the server
(`chisel-oem-test`) runs it on another port with a new empty database, so your original data is not touched.

## 5. If you change to SegFormer

### 5.1 What changes, and what does not

| Part | Change? |
|---|---|
| `server.py` and `libs/postprocess_semantic.py` | **No change.** A SegFormer ONNX file has the same input and output (`probs`, 1 x 1 x 1280 x 1280). Checked: the real server code loaded SegFormer road and building models, answered HTTP 200 on three Singapore crops, and wrote no errors to its log |
| the info file `.onnx.json` | made by the pipeline, as for the Unet. SegFormer thresholds: road 0.70, building 0.65 |
| the model files | replace `models/<class>.onnx` and `.onnx.json` |
| training | another config: `architecture: segformer`, `encoder: mit_b0_imagenet` (or `mit_b1_imagenet`, `mit_b2_imagenet`), in `pipeline/pipeline_oem_segformer.yaml` |

### 5.2 Steps

1. **Train it.** `python -m src.orchestration.pipeline --config pipeline/pipeline_oem_segformer.yaml --local --queue kaggle --classes road,building --param data.clearml_dataset_id=<id>`. For one class only, give `architecture` and `encoder` for that class in the `classes:` block of the pipeline YAML. Other classes can stay on the Unet: the server does not care which architecture a model has.
2. **Take the files of each `train_<class>` task in ClearML:** the artifacts `onnx_shrunk` and `onnx_meta`. Save them as `models/<class>.onnx` and `models/<class>.onnx.json`.
3. **Check the sha256** of each `.onnx` against `files.onnx_shrunk.sha256` in its info file.
4. **Measure memory and time** with all four models: `python -m src.gates.serve_check --models <folder> --tiles 1`.
5. **Restart the server.** Do not put backups inside `models/`: the Dockerfile copies the whole folder into the image.
6. **To go back:** copy the previous models and their `.json` files back, then restart.

### 5.3 What SegFormer b0 costs and gives (measured)

| | Unet / ResNet-34 | SegFormer b0 |
|---|---|---|
| Model file (int8) | 24.6 MB | about 4 MB |
| Four models loaded together (this Mac) | 2.80 GiB | **5.50 GiB** (assumed limit 8 GiB then; the production pod's memory request is 16 GiB, limit 32) |
| Time for one 1280 px request, four models | 4.66 s | 2.62 s |
| Training on a Kaggle GPU | about 1 h 50 min | about 5 to 5.5 h |
| **Road IoU** (120 val crops, server's native scale) | **0.606** | 0.546 |
| **Building IoU** | **0.800** | 0.745 |
| Road recall | 0.779 | 0.715 |
| Building recall | 0.899 | 0.846 |

**SegFormer b0 is smaller on disk and faster, but it scores about 0.06 IoU lower on both classes, uses twice the memory
when serving, and takes about three times as long to train.** On these results there is no reason to switch. Water and
vegetation have not been compared yet.

### 5.4 A caution about disagreement

On three real Singapore crops, the two sets of models do not always agree. On a 1,677 px crop the building area was
154,847 m2 (Unet) against 152,172 m2 (SegFormer), close. On a 3,354 px crop the road area was 133 m2 against 5,373 m2 and
the building area 1,106 m2 against 199 m2, far apart. Without labelled Singapore crops, nobody can say which is right. A
small labelled set of Singapore crops (50 to 100) is the way to settle questions like this.

### 5.5 If you still want SegFormer

Try `mit_b1_imagenet` or `mit_b2_imagenet` (bigger, slower, more memory), per class, and keep the Unet for any class where
it scores higher. Check the memory first: the b0 models alone use 5.5 GiB (of the 16 GiB memory request of the production pod; the 8 GiB assumed when this was written was wrong).

## 6. How to roll back everything

```bash
cd "lectern-models/Chisel"
git checkout server.py
rm libs/postprocess_semantic.py
rm models/*.onnx.json
cp ~/Desktop/chisel_yolo_backup/*.onnx models/
(cd models && shasum -a 256 -c ~/Desktop/chisel_yolo_backup/SHA256SUMS)
```

Restoring only the YOLO `.onnx` files and deleting the `.onnx.json` files is also enough: the patched `server.py` then
takes the YOLO path for every model.
