# How Chisel really works: old YOLO, new, and flex, side by side

## 0. How to read this

This document follows one map crop through Chisel, from the user drawing an area to the coloured masks on the map, and
compares the three versions of the model server:

| Name used here | What it is | Where the code is | Models |
|---|---|---|---|
| **old** | the committed YOLO server | `chisel - sitmulate /lectern-models/Chisel`, commit `3b9c277` | the four YOLO files, `~/Desktop/chisel_yolo_backup` (checksums OK) |
| **new** | the same server plus the semantic patch and road gap closing | `chisel-oem-test` | `models_new`: four Unet/resnet34, fixed 1280 x 1280 |
| **flex** | `chisel-oem-test` plus flexible-size inference | `chisel-oem-flex` | `models_flex`: three Unet/resnet34 with a flexible size, one SegFormer b0 (water) at fixed 1280 |

**The running example** is two real Singapore crops from `chisel-oem-test/inputs/`, sent to all three servers *(run
here on 2026-11-26)*:

| Crop | Size (w x h) | Visible pixels | Which path it takes |
|---|---|---|---|
| `sg_932d8e83.png` | 1677 x 1677 | 2,209,800 (79%, a circle) | the large-image path |
| `sg_fe0b9389.png` | 249 x 469 | 116,781 (100%) | the small-image path |

How the outputs were made: each server ran as itself (`python server.py`) on this Mac. For **old**, that is the
`lectern-models/Chisel` folder as it is now: its only change from commit `3b9c277` is the semantic branch, which the
YOLO files (they have no info file) never take, so it runs the committed YOLO code. The script
`docs/learn_chisel/compare_servers.py` sent each crop exactly as the Chisel backend does. All three used the Python
environment of `chisel-oem-test` (onnxruntime 1.31.1, not the production 1.28.0), so the **times are a rough guide**.
`total_area` was set to visible pixels x 0.36 m2 (0.6 m per pixel), as `chisel-oem-test/run_test.py` does; the real
backend sends the area the user drew. Every number marked *(run here)* is from these runs. Code is quoted with its file
and line, and nothing in the server folders was changed.

Your earlier documents go deeper into parts of this: `CHISEL_MODEL_SERVICE.pdf` (old vs new, step by step),
`CHISEL_OLD_VS_NEW.pdf` (image sizes and the x32 rule) and `CHISEL_IMAGE_SIZE_AND_GSD.pdf`.

## 1. The whole picture: from the user's drawing to the map

```
 BROWSER (Chisel web app)
   the user draws an area on the map
   the app exports that piece of the map as a PNG: RGBA, transparent outside the drawing, about 0.6 m per pixel
   it sends the area's facts (area in m2, extent, projection, shape) and uploads the PNG to S3 via a one-time link
        |
 S3 (file store; "floci" in the local stack)
   the upload is checked and reported as "clean" or "malicious"
        |
 CHISEL BACKEND  (lectern-chisel-service)
   RpcService.handle_map_segment_upload   (src/services/rpc_service.py)
     clean:  read <target id>/image from S3
             make a GeoTIFF copy (the image with its map position) and store it
             ModelService.segment_map_segment(image bytes, target.area)   ------------------+
             for each result: a Mask row (category, area) in Postgres                       |
                              the mask PNG in S3 as <target id>/masks/<mask id>             |
             target status -> "completed"   (malicious -> "malicious", an error -> "failed")|
                                                                                            |
 MODEL SERVICE  (the server compared in this document)   <----------------------------------+
   POST /predict  {"map_segment_image": <base64 PNG>, "total_area": <m2>}
   ->  {"result": [{"category": "road", "area": 49538.2, "mask_image": <base64 PNG>}, ... ]}
```

The call is `ModelService.segment_map_segment` in `src/libs/model_service.py` of the backend, with a time limit of
660 s. The same call runs again when a user resets a target (`report_service.py:304`). The browser side is described
from the backend's code; the web app's own code was not read here.

> **In layman's terms:** the user cuts a piece out of the map. The backend files it, then asks the model service: "what
> is in this picture, and how many m2 of each?". The model service answers with one coloured stencil per kind of thing
> and its area. The backend stores the stencils and shows them on the map.

**The model service keeps nothing.** No database, no files: every request stands on its own, which is why the three
versions can be swapped behind the same backend (`MODEL_SERVICE_URL` in the backend's settings; the flex stack points it
at port 3003).

## 2. Inside the model service: one request, the same skeleton in all three

All three versions share this skeleton (`chisel-oem-test/server.py` line numbers; the old server has the same lines
without the gap closing, flex adds its own branch at step 4):

| Step | What happens | Where |
|---|---|---|
| 0. Start-up (once) | load the four ONNX files; a `<name>.onnx.json` info file marks a model as semantic and gives its threshold; flex also reads `dynamic_size` | `setup`, `:174`; info file `:96` |
| 1. Decode | base64 -> PNG -> RGBA image; a missing field is HTTP 400 | `decode_request`, `:206` |
| 2. Measure | visible = alpha > 0 (inside the drawing); `area_per_pixel = total_area / visible pixels`; no visible pixels -> empty masks; more than 40 million visible pixels -> empty masks (`PIXEL_SIZE_LIMIT`) | `:301`, `:314-318`, `:65` |
| 3. Choose the size path | a side larger than 1280 -> cut into 1280 tiles; otherwise letterbox the whole image to 1280 x 1280 (flex: its flexible models skip this) | `:324` |
| 4. Predict | every tile x model is a job on a thread pool of 2 (`THREAD_POOL_SIZE`) | `_predict_single_model`, `:240`; `:62` |
| 5. Post-process | turn the model's output into a 0/255 mask the size of the tile: YOLO or semantic (section 4) | `postprocess.py` / `postprocess_semantic.py` |
| 6. Clean | stitch the tiles, cut back to the image size, keep visible pixels only; new and flex: road gap closing | `:405` |
| 7. Decide | one class per pixel; visible pixels nobody claimed become `open` | `generate_labeled_masks`, `:410` |
| 8. Package | colour each mask, encode it as PNG, `area = mask pixels x area_per_pixel` | `:416-424` |

So the **area is not measured by the model**: it is the number of mask pixels times the area per visible pixel. For the
large crop, `total_area` was 2,209,800 x 0.36 = 795,528 m2, so every pixel stands for 0.36 m2.

## 3. The three versions at a glance

| | old (YOLO) | new (fixed 1280) | flex |
|---|---|---|---|
| Model type | YOLOv11 segmentation: boxes, then masks | Unet/resnet34, one probability per pixel | Unet/resnet34 at a flexible size (3 classes) + SegFormer b0 at 1280 (water) |
| Model input | always 1280 x 1280 | always 1280 x 1280 (the file accepts nothing else) | any size that is a multiple of 32 |
| Small image (both sides 1280 or less) | letterbox: **enlarged** to 1280 | letterbox: **enlarged** to 1280 | padded with 0 to the next multiple of 32, **not resized** |
| Large image | padded with black to a multiple of 1280, cut into 1280 tiles | the same | full 1280 tiles, the last one moved back to the edge: **no padding** |
| Threshold | per class in the server's settings (`confidence`) | per model, from its info file | per model, from its info file |
| Post-processing | `postprocess_yolo_masks` | `postprocess_semantic_masks` | probabilities kept and combined, then thresholded (`infer_flex`) |
| Road gap closing | no | yes (`road:9:60`) | yes (`road:9:60`) |
| Tie order (section 7) | vegetation, building, water, road | vegetation, building, water, road | vegetation, building, **road, water** |

## 4. The model step in each version

### 4.1 old: YOLO segmentation (`libs/postprocess.py`)

YOLO finds **objects as boxes** first, then draws a mask for each box. One model run on a 1280 tile gives two outputs:

- `output0`, shape (1, 37, 33,600): 33,600 candidate boxes (YOLO looks at three grids, 160 x 160 + 80 x 80 +
  40 x 40 = 33,600), each with a box, a confidence and 32 mask coefficients.
- `output1`, shape (1, 32, 320, 320): 32 "prototype" mask pictures at a quarter of the input size.

`postprocess_output` (`:222`) keeps the boxes above the class's `confidence`, removes overlapping duplicates (`nms`,
`:300`), and `process_masks` (`:50`) builds each box's mask as a mix of the 32 prototypes, enlarges it from 320 to 1280,
and for building and water (`use_bbox_cropping: True`) cuts it off at the box edge (`:156`). `postprocess_yolo_masks`
(`:349`) then merges all boxes' masks and thresholds them (`:397`).

Two consequences you can see in the results: masks are drawn at a **quarter of the resolution** and enlarged, so fine
things like roads come out soft and broken; and box cropping gives **straight edges** to curved shapes.

### 4.2 new: semantic segmentation (`libs/postprocess_semantic.py`)

The Unet gives **one probability per pixel**, `probs` (1, 1, 1280, 1280), already through a sigmoid
(`ONNX_EXPLAINED.md`, section 2). `postprocess_semantic_masks` (`:19`) removes the letterbox padding, resizes the
probabilities back to the tile's size (`:37`) and keeps the pixels above the info file's threshold (`:39`). No boxes, no
prototypes: the mask is computed at full resolution.

Then `apply_gap_closing` (`libs/gap_close.py`) does a morphological close of 9 px on the road mask and removes road
pieces under 60 px, once on the whole stitched mask. Its own note says the effect is small (pieces per road
1.31 -> 1.20, IoU 0.624 -> 0.620, tested offline).

### 4.3 flex: the same models, fed at their real size (`libs/flex_inference.py`)

A model whose info file says `"dynamic_size": true` skips the letterbox and the 1280 slicing:

- `to_input` (`:23`) pads a tile with zeros to the next multiple of 32 and runs it **at its own size**.
- `tile_starts` (`:16`): an image up to 1280 px is run in one piece; a larger one is cut into **full** 1280 tiles, and
  the last tile of a row is moved back so it ends at the image's edge.
- `infer_flex` (`:39`) keeps the **probabilities** of overlapping tiles (their maximum, `:63`), and thresholds once at
  the end (`:71`).

A model **without** `dynamic_size` still takes the old path. In `models_flex` that is water, a SegFormer b0 exported at
a fixed 1280 (`server.py:331-342` splits the models into `flex_cats` and `legacy_cats`).

## 5. Image size: the one difference that matters most

Checked with the servers' own functions *(run here)*:

| Crop | old and new | flex (its three flexible models) |
|---|---|---|
| 249 x 469 (small) | letterboxed to 1280 x 1280: **enlarged r = 2.729**, so a 10 px road becomes 27 px wide | padded to **256 x 480** (next multiple of 32), r = 1, a 10 px road stays 10 px |
| 1677 x 1677 (large) | padded with black to **2560 x 2560**, 4 tiles; only **43%** of the pixels sent are real image | 4 tiles of 1280 starting at 0 and 397 on each axis, overlapping by 883 px; **no padding** |

> **In layman's terms:** the models learned what a road looks like at 0.6 m per pixel. The old and new servers blow a
> small picture up almost three times before showing it to the model, so every road looks three times wider than any
> road it has seen. Flex shows the picture at its real size.

What the large path costs the fixed servers: 57% of the pixels they send for this crop are black padding, but the
image itself is never resized, so the model sees the right scale. The small path is where the fixed servers go wrong.

## 6. The real comparison

### 6.1 The large crop (1677 x 1677)

![The large crop and what each server returned](images/chisel_explained/sg_932d8e83_compare.png)

*Colours: purple building, yellow road, green vegetation, blue water, peach open.*

| Area in m2 *(run here)* | old | new | flex |
|---|---|---|---|
| vegetation | **571,308** | 261,436 | 273,304 |
| building | 155,784 | 154,847 | 175,312 |
| road | 31,375 | 49,538 | 53,503 |
| water | 0 | 3,000 | 2,548 |
| open | 37,061 | 326,707 | 290,861 |
| time for the request | 29.4 s | 19.4 s | 23.4 s |

![Road masks of the large crop](images/chisel_explained/sg_932d8e83_road_masks.png)

How much the servers' masks agree, as IoU between two servers' masks of the same class (1 = identical) *(run here)*:

| Class | old vs new | new vs flex | new and flex share the trained weights? |
|---|---|---|---|
| building | 0.467 | **0.856** | yes (task `b0fb3ae8`) |
| road | 0.306 | **0.793** | yes (task `79c4c7c5`) |
| vegetation | 0.457 | **0.889** | no (`80d1379c` vs `66b138f0`) |
| water | 0.000 | 0.427 | no (Unet vs SegFormer) |

How to read it:
- **old vs new** is a different model (YOLO vs Unet), and it shows: old paints vegetation over more than twice the area,
  including lawns and bare ground that new and flex leave `open`, and its roads are broken fragments (the road figure).
  That fits section 4.1: masks drawn at a quarter of the resolution.
- **new vs flex** on the large crop is mostly the *same* model fed slightly differently (overlapping full tiles instead
  of padded ones), and the masks agree closely (0.79 to 0.89). On large images, flex changes little.
- These agreements are **not accuracy**. There are no labels for these crops, so the numbers say how alike two servers'
  answers are, not which one is right.

### 6.2 The small crop (249 x 469)

![The small crop and what each server returned](images/chisel_explained/sg_fe0b9389_compare.png)

| Area in m2 *(run here)* | old | new | flex |
|---|---|---|---|
| vegetation | 23,112 | 4,516 | 5,895 |
| building | 6,762 | **0** | **11,905** |
| road | 5,569 | **820** | **4,391** |
| water | 0 | 1,702 | **14,218** |
| open | 6,598 | **35,004** | 5,632 |
| time for the request | 6.5 s | 4.6 s | **1.7 s** |

How to read it:
- **new finds no buildings at all** and almost no road, and calls 83% of the crop `open`. In the figure its few road
  marks run through the middle of the building block. This is the 2.729x enlargement of section 5: the model sees buildings and roads at
  almost three times the size it learned.
- **flex finds the buildings and the roads** (11,905 and 4,391 m2), with the same building and road models as new. The
  only difference is that it feeds the crop at its real size.
- **flex's water (14,218 m2) is wrong**: there is no water in this crop, and the figure shows blue over grey ground and
  roads. Flex's water model is the SegFormer that still goes through the old letterbox path (section 4.3), so it sees the
  crop enlarged 2.7x like new does. That is likely, but not proven, to be the cause.
- **flex is the fastest** here (1.7 s against 4.6 s), because it runs 256 x 480 pixels instead of 1280 x 1280 for its
  three flexible models.

## 7. Who wins a pixel two classes both claim

Every mask that reaches step 7 is 0 or 255. `generate_labeled_masks` gives a pixel to a class only if that class's value
is **strictly greater** than the best so far (`mask_processor.py:38`). With 0/255 masks, a later class can never beat
an earlier 255, so **the class listed first wins** *(run here, one pixel that both vegetation and road claim)*:

```
order ['vegetation', 'building', 'water', 'road']: pixel goes to ['vegetation']
order ['road', 'vegetation', 'building', 'water']: pixel goes to ['road']
```

The order is the order of `DEFAULT_MODEL_SETTINGS` in the server: vegetation, building, water, road. **Flex changes it
without saying so**: its flexible models' masks are added first and the legacy water mask after, so the order becomes
vegetation, building, road, water (the order of flex's `result` list confirms it *(run here)*). In flex a pixel that both
road and water claim goes to road; in old and new it goes to water. Pixels nobody claims, inside the drawing, become
`open` (`mask_processor.py:50-51`).

## 8. What is set where

| Setting | Value | Where | Kind |
|---|---|---|---|
| Classes, their order, their colours | vegetation, building, water, road; BGRA colours | `DEFAULT_MODEL_SETTINGS` (`server.py:27`), `COLOR_DICTIONARY` (`:76`) | hardcoded (overridable by env `MODEL_SETTINGS`, `COLOR_DICTIONARY`) |
| YOLO confidence per class | vegetation 0.10, building 0.06, water 0.75, road 0.13 | `DEFAULT_MODEL_SETTINGS` | hardcoded, old only |
| Semantic threshold per class | e.g. road 0.6 in `models_new` | each model's info file | from training |
| Input size, slice size | 1280, 1280 | env `INPUT_SIZE`, `SLICE_SIZE` | config |
| Flex tile, overlap | 1280, 0 | env `FLEX_TILE`, `FLEX_OVERLAP` | config, flex only |
| Gap closing | `road:9:60` | env `GAP_CLOSING` | config, new and flex |
| Largest image | 40 million visible pixels | env `PIXEL_SIZE_LIMIT` | config |
| Threads | 2 workers, 2 threads per model | env `THREAD_POOL_SIZE`; `intra_op_num_threads` | config / hardcoded |
| `total_area` | the area the user drew, in m2 | the backend (`target.area`) | from the request |

## 9. Limits of this comparison

- **One run of each server, two crops.** The figures show the pattern; they are not a benchmark.
- **No labels.** Agreement between servers is not accuracy. To know which version is right you need labelled crops.
- **Not the production environment**: this Mac (ARM), onnxruntime 1.31.1, no CPU or memory limits. For those, use the
  Docker serve check (`GATES_EXPLAINED.md`, section 3.3).
- **The new server here is `chisel-oem-test` with `models_new`.** The four models deployed in
  `lectern-models/Chisel/models` are an earlier set (different tasks and thresholds); the serving code is the same
  except for the gap closing.
- The web app and the S3 upload check were not run; section 1 describes them from the backend's code.

## 10. Check your understanding

1. *A user draws a small area, and the exported crop is 600 x 400 px. Which versions enlarge it, and by how much?*
   Answer: old and new letterbox it to 1280, so r = 1280 / 600 = 2.13. Flex pads its flexible models to 608 x 416 (the
   next multiples of 32) and does not resize them; its water model is still enlarged 2.13x.
2. *Why can the area of a class never be bigger than `total_area`?*
   Answer: every visible pixel goes to exactly one class or to `open` (step 7), and `area = pixels x total_area /
   visible pixels`. So the five areas always add up to `total_area`. *(Checked on all six results: for the large crop
   each server's five areas add up to 795,528.0 m2, the `total_area` sent.)*
3. *In flex, road and water both claim a pixel. Which wins, and would the same happen in new?*
   Answer: road in flex, water in new. Flex adds the legacy water mask last, which changes the order.
