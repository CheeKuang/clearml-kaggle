# ONNX explained: from a trained model to the file the Chisel server runs

## 0. How to read this

This document follows **one model**, the trained road model `road_aug_ft` (Unet/resnet34, ClearML task
`654873230ae94b8391745120e2798006`, threshold 0.55), from the PyTorch checkpoint to the file in the server's
`models/` folder. Every step says which file and lines do it, and shows what the step does to the road model.

- Output marked *(run here)* was printed on this Mac on 2026-11-26 with the code on disk.
- The **info file** is `<class>.onnx.json`, the small file next to each model: the threshold the server uses, plus where the model came from (task, commit, sha256, scores). The server's code (and `serving/chisel_server.patch`) calls the same file the *sidecar*.
- Numbers marked *(from the training run)* were written into the model's info file on Kaggle and were not re-run,
  unless the text says they were.
- The trained road file on this Mac is the **shrunk** one (`data/candidates/road_aug_ft/road.onnx`, 24.6 MB). The
  full 97.7 MB file of that run is only in ClearML. Where a full file is needed, an **untrained** road model is used
  instead (`python -m src.export_onnx --random --data road ...`): same architecture, same size, random weights.

The pipeline doc (`PIPELINE_START_TO_END.md`, Stage I) has a shorter version of this. This document goes step by step.
Section 13 opens the file itself: what is inside it, how a tile flows through it, and what onnxruntime does to it.
Section 14 does all of it on a tiny model with nine weights, so every number can be checked by hand.

## 1. The whole picture

```
 ON THE KAGGLE AGENT, inside the train_road step (export_for_server, src/training/train.py:234-281)
   best.ckpt (PyTorch, outputs logits)
     |
     | (1) export_model        wrap with a sigmoid, torch.onnx.export at 1 x 3 x 1280 x 1280
     v
   onnx/road.onnx  (97.7 MB, float32 weights)
     | (2) parity check      the same random input through PyTorch and onnxruntime: equal within 0.001?
     | (3) info file         onnx/road.onnx.json: class, threshold 0.55, the input/output contract
     | (4) shrink            int8 weights -> onnx/shrunk/road.onnx  (24.6 MB)
     | (5) record            sha256 + size of both files, task id, git commit -> into the info file
     | (6) validate          IoU of both files through the server's own pre/post-processing
     v
   artifacts uploaded to ClearML: onnx, onnx_shrunk, onnx_meta (= the info file)

 AFTER THE PIPELINE
   (7) serve_gate_post, then the Docker serve check on your Mac (GATES_EXPLAINED.md, section 3.3)
   (8) deploy: onnx_shrunk as models/road.onnx + onnx_meta as models/road.onnx.json in the Chisel server
```

New words, one sentence each:

- **ONNX**: a file format that holds a trained network (its operations and its weights) so that it runs without
  PyTorch.
- **onnxruntime**: the library that runs an ONNX file. The Chisel server uses it, on CPU.
- **graph / node**: the network inside the file is a list of operations (nodes: `Conv`, `Relu`, `Add`, ...) wired
  together; together they are the graph.
- **weight tensor** (an "initializer" in ONNX): the learned numbers a node uses, stored in the file.
- **opset**: the version of the ONNX operation set the file uses (17 here). **IR version**: the version of the file
  format itself (8 here).
- **info file**: the small `road.onnx.json` next to the model. The server reads the threshold from it.
- **parity**: the ONNX file gives the same output as the PyTorch model, within a tolerance.
- **int8**: a whole number from -128 to 127, stored in 1 byte instead of the 4 bytes of a float32.
- **`Cast`, `Mul`, `Add`**: three ONNX operations. `Cast` changes a number's type (int8 to float32), `Mul` multiplies,
  `Add` adds. The shrink uses the three together to turn stored int8 weights back into float32 (section 14.5).

> **In layman's terms:** the trained model is a recipe written in PyTorch's language. Export translates it into
> ONNX, the shop's language, and the parity check proof-reads the translation. The shrink writes the numbers in a
> shorter hand to make the file four times smaller. The info file is the label on the jar: what it is, when to call a
> pixel "road", and who made it. Validate cooks it once in a copy of the shop's oven.

## 2. Step 1: export (`export_model`, `src/export_onnx.py:90-116`)

**What `torch.onnx.export` does.** It runs the model **once** on a dummy input (random numbers, 1 x 3 x 1280 x 1280)
and records every operation that happens, with its weights, into the graph. The file then holds that recording, not
Python code. That is why it runs without PyTorch.

```python
model = torch.nn.Sequential(network.cpu().eval(), torch.nn.Sigmoid()).eval()     # line 95
torch.onnx.export(model, dummy, str(out), input_names=["images"], output_names=["probs"],
                  opset_version=opset, dynamo=False)                                # lines 99-100
```

**The contract** (what goes in and what comes out; the server is written against it):

| | Name | Shape | Values |
|---|---|---|---|
| Input | `images` | 1 x 3 x 1280 x 1280 | RGB, each pixel / 255, so 0 to 1. No mean/std normalisation |
| Output | `probs` | 1 x 1 x 1280 x 1280 | probability of "road" for every pixel, 0 to 1 |

Three choices in it, and why:

- **A sigmoid is added inside the file, always.** The network itself outputs **logits**: any number, minus to plus
  infinity. The sigmoid, `1 / (1 + e^-logit)`, squeezes a logit into a probability between 0 and 1. It is hardcoded
  (`torch.nn.Sequential(network, torch.nn.Sigmoid())`, `src/export_onnx.py:95`), so every file this repo exports has
  it, whatever the architecture (Unet, SegFormer) or the number of classes. There is exactly one `Sigmoid` node in the
  road file (section 13.1).

  *Why it is always a sigmoid.* The whole repo treats the output as a per-pixel, per-class probability:
  - Training uses `binary_cross_entropy_with_logits` and `DiceLoss(..., from_logits=True)` (`src/training/module.py`
    lines 80 and 97), which apply a sigmoid to the logits inside the loss.
  - Validation and the threshold sweep call `.sigmoid()` on the logits (`module.py:141`, `sweep.py:49`).
  - So the threshold in the info file (0.55) was chosen on probabilities. The server compares the file's output with
    it, and the file has to give the same kind of number.
  - There is no `softmax` anywhere in `src/`. A sigmoid scores each class on its own (a pixel can be 0.9 road and 0.8
    building); a softmax would force the classes of a pixel to compete and sum to 1. The server does its own
    winner-take-all between the classes after thresholding (`serving/postprocess_semantic.py`), so the file does not
    need to.
  - It would be wrong for a model trained with softmax and cross-entropy. This repo has none, so it never comes up.

  *What goes wrong without it?* A logit of 0.2 is a probability of 0.55: the threshold 0.55 *as a probability* is the
  logit **0.2007**. If the server compared the raw logits with 0.55, some pixels would land on the wrong side. On the
  trained road model, 24 val tiles, the pixels inside the crops *(run here)*:

  | Threshold t | Pixels above t (correct) | Pixels on the wrong side if logits were compared | As a share |
  |---|---|---|---|
  | 0.30 | 158,049 | 12,103 | 7.7% |
  | 0.50 | 149,028 | 5,167 | 3.5% |
  | **0.55** (this model) | 146,962 | 3,579 | **2.4%** |
  | 0.70 | 140,363 | 1,483 | 1.1% |
  | 0.90 | 125,491 | 14,334 | 11.4% |

  The error is small, not absent: the model is very sure about most pixels (logits from -26 to +9 on one tile), and
  only the pixels near the threshold change side. How large it is depends on the threshold. It is a silent error, with
  no failure and a slightly different mask, which is why the sigmoid is built into the file rather than left to the
  server.

  *One pixel, three ways* (the trained road model, one val tile) *(run here)*:

  | Pixel | Logit (last `Conv`) | After the `Sigmoid` | Above 0.55? |
  |---|---|---|---|
  | (140, 255), clearly road | 8.734 | 0.9998 | yes |
  | (225, 271), clearly not | -26.240 | 0.0000 | no |
  | (235, 198), on the edge | 0.201 | 0.5502 | yes, just |

  The last row is the point: 0.201 is just above the logit 0.2007 that equals 0.55, so the pixel counts. The check
  "probability above 0.55" and "logit above 0.2007" gave the same answer for every pixel of the tile (100.00%): the
  sigmoid does not change which pixels are above the threshold, as long as the threshold is converted with it.
- **1280 x 1280, not the 416 it was trained on.** The server always feeds 1280 x 1280 tiles (`SERVER_INPUT_SIZE`,
  line 39). A convolutional network like this Unet applies the same small filters everywhere, so a model trained on
  416 crops runs on larger tiles: the same export at 1000 x 1000 also worked and passed parity *(run here)*. What has to
  match is the **size of a pixel on the ground** (0.6 m), not the tile size. The exported file, though, is fixed at the
  size it was exported at: it accepts only 1 x 3 x 1280 x 1280 (section 12).
- **RGB / 255 only.** The server does no mean/std normalisation, so the data configs set `mean: null`. A model trained
  with normalisation would get different input in production than in training.

**Look inside the trained road file** (repo root, `PYTHONPATH=. python`):

```python
import collections, onnx
from onnx import numpy_helper
m = onnx.load("data/candidates/road_aug_ft/road.onnx")
shape = lambda v: [d.dim_value for d in v.type.tensor_type.shape.dim]
print("input :", [(v.name, shape(v)) for v in m.graph.input])
print("output:", [(v.name, shape(v)) for v in m.graph.output])
print("ir", m.ir_version, "opset", m.opset_import[0].version, "nodes", len(m.graph.node))
print(collections.Counter(n.op_type for n in m.graph.node).most_common(6))
weights = [numpy_helper.to_array(t) for t in m.graph.initializer]
print(dict(collections.Counter(a.dtype.name for a in weights)), f"{sum(a.nbytes for a in weights) / 1e6:.1f} MB of weights")
```

Output *(run here)*:

```
input : [('images', [1, 3, 1280, 1280])]
output: [('probs', [1, 1, 1280, 1280])]
ir 8 opset 17 nodes 275
[('Add', 57), ('Conv', 47), ('Relu', 43), ('Cast', 41), ('Mul', 41), ('Constant', 20)]
{'float32': 135, 'int8': 41} 24.6 MB of weights
```

How to read it:
- The input and output are exactly the contract above.
- 47 `Conv` and 43 `Relu` are the Unet itself.
- The 41 `Cast` and 41 `Mul` (and 41 of the `Add`) come from the shrink in step 4: one set for each of the 41 weight
  tensors stored as int8.
- Almost all of the 24.6 MB are those 41 int8 tensors. The 135 float32 tensors are the small ones (biases and
  similar) that are left alone.

## 3. Step 2: the parity check (`src/export_onnx.py:102-110`)

**What it checks.** The same random input goes through the PyTorch model and through onnxruntime, and the largest
difference between the two outputs must be at most `PARITY_TOLERANCE = 1e-3` (line 41). If not, the export stops
with `RuntimeError: ONNX parity failed`.

**Why not exactly equal?** The two libraries do the same sums in a different order and with different low-level
routines, and floating-point sums depend slightly on the order. Tiny differences are normal. A big one means the
recording went wrong, for example an operation that onnxruntime does differently.

For the untrained road model *(run here)*: `[export] road.onnx (97.7 MB) output (1, 1, 1280, 1280) max |torch - onnx|
= 4.68e-05`. That is about 20 times below the limit: on a probability between 0 and 1, the two disagree in the fifth
decimal.

What parity does **not** check: whether the model is any good, and whether the server's pre- and post-processing
matches. That is step 6.

## 4. Step 3: the threshold and the info file (`src/export_onnx.py:68-75`, `112-115`)

**The threshold.** After training, the sweep (`src/training/sweep.py`) scores the model on the val split at every
threshold from 0.30 to 0.90 in steps of 0.05, with and without test-time augmentation (TTA: also running flipped
copies of the tile and averaging). `threshold_from_rows` then picks the best threshold **among the rows without TTA**,
because the server does no TTA. A threshold that is best with TTA could be wrong without it.

A worked example, run through the real `threshold_from_rows`:

| Row | TTA | Threshold | IoU (road) |
|---|---|---|---|
| 1 | none | 0.50 | 0.60 |
| 2 | none | 0.55 | **0.62** |
| 3 | none | 0.60 | **0.62** |
| 4 | none | 0.65 | 0.59 |
| 5 | d4 | 0.45 | 0.66 |

| Case | Result *(run here)* | Why |
|---|---|---|
| all five rows | **0.55** | row 5 scores highest but has TTA, so it is ignored; rows 2 and 3 tie, and the lower threshold wins |
| only row 5 | **None** | no row without TTA: the info file gets `"threshold": null` |

The tie goes to the lower threshold because the sweep lists thresholds from low to high and `max` keeps the first
best row. A `null` threshold is not harmless: the Chisel server refuses to start when an info file has no threshold
(`server.py:99-100` in the server repo; read-only, not run here).

**The info file of the trained road model** (`data/candidates/road_aug_ft/road.onnx.json`, written on Kaggle):

| Field | Value | What it is for |
|---|---|---|
| `classes` | `["road"]` | which class this file predicts |
| `threshold` | `0.55` | probability above which a pixel is road. The server reads this |
| `input`, `output`, `input_size`, `tta` | the contract, 1280, `none` | for a human reading the file |
| `architecture`, `opset` | `Unet/resnet34`, 17 | how it was built |
| `source` | task `6548...`, commit `6c1f33d...`, `uncommitted_changes: true` | where it came from (step 5) |
| `files` | sha256 and bytes of `road.onnx` and `shrunk/road.onnx` | to check that a file is the one that was trained (step 5) |
| `server_path_iou` | 32 tiles, IoU 0.6520 full, 0.6515 shrunk | the result of step 6 |

`uncommitted_changes: true` means the code that trained this model had local edits that were not committed, so the
commit alone does not describe it exactly. Worth knowing before you deploy it.

## 5. Step 4: the int8 shrink (`shrink_and_record`, `src/export_onnx.py:119-137`; `src/shrink.py`)

`src/shrink.py` is copied from `chisel-pipeline-convert` and kept identical, so the file production gets is made the
same way as before.

**What it does.** Every weight tensor with at least 16,384 values (`DEFAULT_MIN_ELEMENTS`, `shrink.py:26`) is stored as
int8 instead of float32, plus two numbers to turn it back: a **scale** and an **offset**. In the graph, three new nodes
rebuild the float32 values when the model runs: `Cast` (int8 to float), `Mul` (times the scale) and `Add` (plus the
offset) (`quantize_tensor`, `shrink.py:84-153`). Section 14.5 walks through the three with real numbers.

Steps for one tensor: range = max - min; scale = range / 255; shift so that the minimum lands on -128; round each value
to the nearest step; clip to -128..127. Restored value = int8 x scale + offset. The pipeline doc has this worked by hand
on four numbers (Stage I, Block 2).

**On a real weight tensor** (the biggest one of the untrained road model, `onnx::Conv_613`, a 512 x 512 x 3 x 3
convolution) *(run here)*:

```
tensor 'onnx::Conv_613': shape (512, 512, 3, 3), 2,359,296 values
  min -0.09924  max 0.10233  scale 0.0007905  (= range / 255)  offset 0.00158
  first 5 float : [ 0.01925 -0.01745 -0.01337 -0.01112  0.00295]
  as int8       : [ 22 -24 -19 -16   2]
  restored      : [ 0.01897 -0.01739 -0.01344 -0.01107  0.00316]
  largest error 0.0003952 = 0.50 steps;  mean error 0.0001976
```

How to read it: the first weight, 0.01925, is stored as the whole number 22 and comes back as 0.01897. No weight moves
by more than half a step (0.0003952 = half of 0.0007905), which is what rounding to the nearest step promises.

**Run it on a whole file.** With an untrained model exported as in section 0:

```
python -m src.shrink untrained/road.onnx untrained/shrunk/road.onnx
```

Output *(run here)*:

```
Successfully wrote compressed model at untrained/shrunk/road.onnx.
97.7 MB -> 24.6 MB
```

What happened inside *(run here)*: 41 of the 54 float tensors had at least 16,384 values; they hold 24,383,488 values
and were stored as int8. The other 13 hold 34,881 values (0.14% of the weights) and stay float32, because shrinking
them would save almost nothing. The graph went from 192 to 315 nodes: 41 `Cast`, 41 `Mul` and 41 `Add` were added. It
took 0.1 s. 97,706,741 bytes became 24,592,000, **3.97 times smaller**, close to the 4 times of 4 bytes against 1.

**Why `Cast`, `Mul`, `Add` and not ONNX's own `DequantizeLinear`?** The code comment says `DequantizeLinear` is
"surprisingly slow in OnnxRuntime" (`shrink.py:116`). I did not measure that.

**What the shrink costs.** Three measurements, each saying something different:

| Question | Measured | Result |
|---|---|---|
| Does the output change? | the same random input through the untrained full and shrunk files *(run here)* | yes, a little: mean difference 0.0057, largest 0.52; 0.47% of the pixels end up on the other side of 0.5 |
| Does the road score change? | IoU on 32 val tiles, trained road model | **no, not measurably**: 0.6520 full, 0.6515 shrunk, a drop of 0.0006 *(from the training run; the shrunk score was re-run here and gave 0.6515 again)* |
| Does it use less memory in the server? | one road model in Docker, 8 CPU / 8 GiB *(run here)* | **no, more**: peak 0.70 GiB full, **0.87 GiB shrunk**, same time per request (2.18 s) |

How to read it:
- The untrained numbers exaggerate: random weights have no reason to give stable outputs. The trained model is the one
  that counts, and there the shrink cost 0.0006 IoU.
- The shrink makes the **file** four times smaller (download, storage, the server image). It does not make the
  **running** model smaller: the weights are rebuilt as float32 when the model runs, and in this run the shrunk model
  used 0.17 GiB more at its peak. Section 13.3 shows why: onnxruntime rebuilds the float32 weights once at load, and that
  rebuild costs extra memory while loading (13.4). For the memory limit (16 GiB request), measure the shrunk files, as the Docker check does.

## 6. Step 5: recording where the file came from (`src/export_onnx.py:130-136`; `train.py:254-259`)

`shrink_and_record` writes into the info file the ClearML task id, its web page, the git commit, whether there were
uncommitted changes, and for **both** files the sha256 and the size in bytes.

- **sha256**: a 64-character fingerprint of a file's bytes. Change one byte and it changes completely.

So any `road.onnx` found in production can be checked against the run that made it. For the trained road file:

```
shasum -a 256 data/candidates/road_aug_ft/road.onnx
grep -A2 '"onnx_shrunk": {' data/candidates/road_aug_ft/road.onnx.json | grep sha256
```

Output *(run here)*:

```
cae2c3b59861b009e941f46a4dedccb3095b85adbd8dab2024e81cf6d5202793  data/candidates/road_aug_ft/road.onnx
      "sha256": "cae2c3b59861b009e941f46a4dedccb3095b85adbd8dab2024e81cf6d5202793",
```

The two match, so this file is exactly the `onnx_shrunk` file of task `6548...`, and not the full one. Do this check
before you copy a file into the server.

## 7. Step 6: scoring the files the way the server runs them (`validate_onnx`, `src/export_onnx.py:176-217`)

Parity (step 2) compares two copies of the model with each other. This step asks a different question: does the file
still find roads **when fed the way the server feeds it**? Each val tile goes through the server's path: uint8 pixels
-> RGB / 255 -> onnxruntime on CPU -> threshold -> a 0/255 mask, which is compared with the true mask.

**Two ways the server handles an image** (`scale` in `conf/config.yaml`, `export.onnx.validate`):

| Production image | What the server does | How our 416 px val tile is fed | `scale` |
|---|---|---|---|
| larger than 1280 px (97% of Chisel crops) | cuts it into 1280 px tiles, **no resizing** | at its own size in the top-left corner of a 1280 tile, the rest filled with 0 (`to_native_tile`, lines 162-168) | `native` (default) |
| 1280 px or smaller | **letterbox**: resized to fit 1280, the rest filled with grey 114 (`letterbox`, lines 144-159) | enlarged 3.08 times (1280 / 416), then padded | `letterbox` |

**The score is summed over all tiles, not averaged per tile.** The code adds up true positives (tp: road found),
false positives (fp: road marked where there is none) and false negatives (fn: road missed) over every tile, then
computes IoU = tp / (tp + fp + fn) once. A worked example *(run here)*:

```
A (much road, found well)        IoU 0.900      tp 90, fp 10, fn 0
B (little road, mostly missed)   IoU 0.100      tp 1,  fp 0,  fn 9
summed over both tiles: tp 91, fp 10, fn 9 -> IoU 0.827
mean of the two tile IoUs (NOT what the code does): 0.500
```

Summing weighs every pixel the same. Averaging would let a tile with 10 road pixels count as much as a tile with 100,
which is how a few near-empty tiles can swing a score.

**The trained road model, both scales, the same 32 val tiles** (`scale=both`, seed 42) *(run here, 72 s)*:

| Scale | IoU | Precision | Recall | F1 |
|---|---|---|---|---|
| native (the default) | **0.6515** | 0.7932 | 0.7847 | 0.7890 |
| letterbox | 0.4099 | 0.7050 | 0.4948 | 0.5815 |

How to read it:
- Native, 0.6515, is the same number the training run wrote into the info file, so the file and the check behave the same
  on this Mac as on Kaggle.
- Letterbox scores much lower because the tile is enlarged 3 times: roads look three times wider than anything the
  model saw in training. Recall falls most (0.78 to 0.49): it misses road. This is a property of feeding small images,
  not of the model, and it is why `native` is the default. Most Chisel crops are larger than 1280 px.

## 8. Steps 7 and 8: after the pipeline

- **Checks.** `serve_gate_post` runs all the trained `onnx_shrunk` files together inside the server's limits, on
  Kaggle. Then run the Docker serve check on the same files on your Mac, with the limits enforced. Both are in
  `GATES_EXPLAINED.md`, section 3.
- **Deploy.** For each class, download `onnx_shrunk` and `onnx_meta` from its `train_<class>` task. Copy them into the
  server's `models/` folder as `<class>.onnx` and `<class>.onnx.json`. Check the sha256 against the info file's
  `onnx_shrunk` entry first (section 6).
- **In the server**, per tile and class: RGB / 255, the model, then `postprocess_semantic_masks`
  (`serving/postprocess_semantic.py`). That function removes the letterbox padding, resizes the probabilities back to
  the tile's size, and keeps the pixels above the info file's threshold, giving a 0/255 mask. The server then combines
  the four classes, decides between overlapping ones, and colours the result (`CHISEL_MODEL_SERVICE.pdf`).

## 9. What is set where

| Setting | Value | Where | Kind |
|---|---|---|---|
| Input size | 1280 | `conf/config.yaml`, `export.onnx.size` | config |
| Shrink on/off, method, IR version | true, `integer_weights`, 8 | `conf/config.yaml`, `export.onnx.shrink` | config |
| Validate on/off, tiles, scale | true, 32, `native` | `conf/config.yaml`, `export.onnx.validate` | config |
| Sweep thresholds | 0.30 to 0.90, step 0.05 | `conf/config.yaml`, `sweep.thresholds` | config |
| The threshold in the info file | 0.55 for this road model | the sweep on val (`threshold_from_rows`) | from the data |
| Opset | 17 | `src/export_onnx.py:40`, `DEFAULT_OPSET` (`--opset` on the command line) | hardcoded |
| Parity tolerance | 0.001 | `src/export_onnx.py:41` | hardcoded |
| Letterbox grey | 114 | `src/export_onnx.py:42` (the server's value) | hardcoded |
| Smallest tensor that is shrunk | 16,384 values | `src/shrink.py:26` | hardcoded |

The IR version 8 is set "as in chisel-pipeline-convert's notebook" (the comment in `conf/config.yaml`), so files match
the ones that were deployed before this pipeline existed.

## 10. If something fails

| What you see | Likely cause | What to do |
|---|---|---|
| `RuntimeError: ONNX parity failed: <number>` | an operation is recorded or run differently in ONNX | check the opset and the model's layers; do not ship the file |
| `give --checkpoint and --metadata, or --random` | `python -m src.export_onnx` without a model | pass a checkpoint and its `metadata.json`, or `--random` |
| `"threshold": null` in the info file | no sweep row without TTA (`sweep.tta` lacks `none`), or a multi-class model | keep `none` in `sweep.tta`; the server will not start without a threshold |
| a large `onnx_shrunk_iou_drop` | the int8 shrink hurt this model | compare `onnx_iou` and `onnx_shrunk_iou` in the info file; deploy the full file only if the server can take it |
| sha256 does not match the info file | the wrong file, or a file changed after export | get the file again from the task's artifacts |
| validate is skipped | a multi-class model, or a model trained with mean/std | the server path only covers single-class models with RGB / 255 input |

## 11. Check your understanding

1. *The shrunk road file is 24.6 MB and the full one 97.7 MB. Will the server use about a quarter of the memory with
   the shrunk file?*
   Answer: no. onnxruntime rebuilds the weights as float32 when it loads the file (section 13.3). In Docker the
   shrunk road model peaked at 0.87 GiB against 0.70 GiB for the full one. The shrink saves disk and download, not
   memory.
2. *The best sweep row is threshold 0.45 with TTA `d4`, and the best row without TTA is 0.60. Which goes into the
   info file?*
   Answer: 0.60. The server runs no TTA, so only rows with `tta: none` are considered.
3. *Parity passed with a difference of 0.00005. Does that prove the model finds roads in production?*
   Answer: no. Parity only says the ONNX file matches the PyTorch model. Whether it finds roads the way the server feeds
   it is step 6, and whether that holds on production images needs labelled production crops.

## 12. Try it (about 5 minutes, touches nothing in ClearML)

```
python -m src.export_onnx --random --data road --architecture unet --encoder resnet34_imagenet --out untrained/road.onnx
python -m src.shrink untrained/road.onnx untrained/shrunk/road.onnx
shasum -a 256 untrained/shrunk/road.onnx
```

Expect the parity line (a difference far below 0.001), then `97.7 MB -> 24.6 MB`.

Then break it on purpose: give the 1280 file a 416 tile, the size the model was trained on.

```python
import numpy as np, onnxruntime as ort
s = ort.InferenceSession("data/candidates/road_aug_ft/road.onnx", providers=["CPUExecutionProvider"])
s.run(["probs"], {"images": np.zeros((1, 3, 416, 416), np.float32)})
```

Output *(run here)*:

```
InvalidArgument: [ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Got invalid dimensions for input: images for the following indices
 index: 2 Got: 416 Expected: 1280
 index: 3 Got: 416 Expected: 1280
 Please fix either the inputs/outputs or the model.
```

How to read it: the file was recorded at 1280 x 1280, and onnxruntime checks the shape before running anything. This
is why every image is turned into 1280 x 1280 tiles first, by slicing (native) or by letterboxing (section 7).

## 13. Grok it: what is inside the file, and what onnxruntime does with it

Sections 2 to 8 follow the pipeline. This section opens the file itself, so that "ONNX" stops being a black box. The
running example is the same trained road file, `data/candidates/road_aug_ft/road.onnx` (the shrunk one).

### 13.1 The file is a list of operations plus their numbers

An ONNX file is a **protobuf** message: a structured binary format, like a JSON file packed into bytes. Its layout:

```
ModelProto                       ir_version 8, opset 17, producer "pytorch 2.14.1"
  graph (GraphProto)
    input        images  float32 [1, 3, 1280, 1280]
    output       probs   float32 [1, 1, 1280, 1280]
    node[ ]      the operations, in an order they can run in   (Conv, Relu, Add, Resize, Concat, Sigmoid, ...)
    initializer[ ]  the weight tensors, by name                 (int8 or float32 arrays)
```

*(run here)* The whole file is 24,623,542 bytes. Without the weight tensors it is **60,197 bytes**. The recipe (which
operation, wired to which) is 0.24% of the file; everything else is the learned numbers.

**A node** is an operation with named inputs and named outputs. The wires are just names: an output named `X` is
used by every node that lists `X` as an input. The first nodes of the road file *(run here; `W:` marks a weight
tensor)*:

```
Conv      in=['images', 'W:onnx::Conv_523', 'W:onnx::Conv_524']  out=['/0/encoder/conv1/Conv_output_0']
Cast      in=['W:onnx::Conv_526_quantized']  out=['onnx::Conv_526_cast_tensor']
Cast      in=['W:onnx::Conv_529_quantized']  out=['onnx::Conv_529_cast_tensor']
...
```

How to read it:
- The first `Conv` takes the image and two weight tensors: the filter `onnx::Conv_523` and the bias `Conv_524`. Its
  filter is 64 x 3 x 7 x 7 = 9,408 values, under the 16,384 of the shrink, so it stayed float32 and needs no `Cast`.
- Each `Cast` starts the rebuild of one int8 weight tensor (`..._quantized`) from section 5.

**What is not in the file.** There is no `BatchNormalization` node *(run here: 0)*, although resnet34 has one after
almost every convolution. The exporter merged each one into the convolution before it, which is the same maths done in
one step. There is exactly one `Sigmoid`: the one the export adds at the end (section 2).

### 13.2 One tile through the graph

The shape of what comes out of every main step, for a real val tile (`baybay_10_0_0.png`, 416 px, placed native in a
1280 tile) *(run here)*:

```
           step         shape out               part of the Unet
 encoder   Conv         [1,  64, 640, 640]      the first convolution, stride 2: half the size
           MaxPool      [1,  64, 320, 320]      half again
           Conv         [1, 128, 160, 160]      resnet34 stage 2
           Conv         [1, 256,  80,  80]      stage 3
           Conv         [1, 512,  40,  40]      stage 4: the deepest, 32 times smaller than the tile
 decoder   Resize       [1, 512,  80,  80]      double the size
           Concat       [1, 768,  80,  80]      join the encoder's 80 x 80 output: 512 + 256
           Conv         [1, 256,  80,  80]
           Resize, Concat, Conv  -> 160, 320, 640  the same three steps (384, 192, 128 joined)
           Resize       [1,  32, 1280, 1280]    back to the tile size
           Conv         [1,  16, 1280, 1280]
 head      Conv         [1,   1, 1280, 1280]    one number per pixel: the road logit
           Sigmoid      [1,   1, 1280, 1280]    the probability, 0 to 1
```

Result for this tile: 11.0% of the pixels inside the 416 px crop are above the threshold 0.55, and 0.0% in the zero
padding around it.

How to read it:
- The **encoder** halves the size five times (1280 to 40) while the number of channels grows (64 to 512): fewer, more
  abstract "where is road-like structure" numbers.
- The **decoder** doubles the size back, and at each size **joins** (`Concat`) the encoder's output of the same size.
  That join is what makes it a U-Net: the fine detail from the way down is added back on the way up.
- Between the steps the trace also shows tiny `Concat` outputs of shape `[4]`. They build the target size for each
  `Resize` from the input's shape (`Shape` -> `Slice` -> `Concat`) while the model runs. That is why a static shape
  check of the file cannot tell the sizes after a `Resize`, and why the same network also exported at 1000 x 1000
  (section 2).

> **In layman's terms:** the encoder zooms out step by step until it sees the whole tile as a rough map of "road-ish"
> areas. The decoder zooms back in, and at every zoom level it lays the sharper picture from the way down on top, so
> the final road outline is both right in place and sharp at the edges.

### 13.3 What onnxruntime does before it runs anything

When the server creates an `InferenceSession`, onnxruntime **rewrites the graph** first. The server asks for the
strongest level, `ORT_ENABLE_ALL` (`_setup_session` in the server's `server.py`). The same road file at three
levels *(run here, by saving the rewritten graph that onnxruntime builds)*:

| Optimisation level | Nodes | `Cast` / `Mul` | `Conv` | Fused steps | Weights held |
|---|---|---|---|---|---|
| none (`ORT_DISABLE_ALL`) | 255 | 41 / 41 | 47 | none | 24.4 MB int8 + 0.2 MB float32 |
| basic | 117 | 0 / 0 | 47 | none | **97.7 MB float32** |
| all (**the server**) | **57** | 0 / 0 | 3 | `FusedConv` | **97.7 MB float32** |

Two rewrites explain the table:
- **Constant folding.** An operation whose inputs are all fixed (here `Cast` -> `Mul` -> `Add` on a stored int8
  tensor) gives the same answer every time, so onnxruntime computes it **once, at load**, and keeps only the result.
  Every int8 tensor is turned back into float32, and the int8 copies are dropped.
- **Fusion.** A `Conv` followed by a `Relu` becomes one `FusedConv` step, which writes its output once instead of
  twice. 44 of the 47 convolutions are fused.

So **in memory, the shrunk model is the full model again**. The int8 form exists only on disk and in transit.

(onnxruntime warns that a graph saved at this level "may contain hardware specific optimizations". That only matters
for the saved copy used here to look inside; the server does its own rewrite on its own machine at every start.)

### 13.4 The memory, explained

The untrained road model, full and shrunk, at the server's level and with optimisation off, each in a fresh process on
this Mac *(run here, one run each; the Mac's own peak measurement, so the numbers differ from Docker's)*:

| File | Optimisation | Peak after loading | Peak after one run | Time of one run |
|---|---|---|---|---|
| full | all (server) | 0.16 GiB | 1.31 GiB | 2.11 s |
| full | none | 0.16 GiB | 1.37 GiB | 2.11 s |
| shrunk | all (server) | 0.35 GiB | **1.50 GiB** | 2.29 s |
| shrunk | none | 0.08 GiB | **1.29 GiB** | 2.23 s |

How to read it:
- At the server's level the shrunk file peaks **0.19 GiB higher** than the full one, and the extra is there right
  after loading (0.35 against 0.16 GiB), so it comes from the folding of 13.3. The copies alone explain little of it:
  the full model holds the same 97.7 MB of float32 weights, so the only extra copy is the 24.6 MB of int8, about
  0.02 GiB. Most of the 0.19 is something else during the folding (temporary buffers, perhaps), which I did not trace.
- With optimisation off, the int8 weights stay int8 and are turned into float32 at every run instead. That gives the
  lowest peak (1.29 GiB), and on this Mac the run was not slower than the server's setting. The server's settings are
  not ours to change, so this is knowledge for the memory budget, not a recommendation.
- Do not multiply 0.19 by four. In the Docker check, four shrunk models together peaked 0.28 GiB above four full
  ones (1.87 against 1.59 GiB, section 3.3 of `GATES_EXPLAINED.md`; trained against untrained weights, same
  architecture). So the extra does not add up per model. My guess is that it is a short spike while each model loads,
  one after another; I did not measure that.

### 13.5 Where the time goes

onnxruntime's own profiler on one run of the trained road file, at the server's settings (2 threads, `ORT_ENABLE_ALL`)
*(run here)*:

| Step type | Steps | Time | Share |
|---|---|---|---|
| `FusedConv` (Conv + Relu) | 44 | 2.00 s | 92.9% |
| `Conv` | 3 | 0.11 s | 5.1% |
| `Concat` | 4 | 0.03 s | 1.5% |
| `Resize` | 5 | 0.01 s | 0.4% |
| `MaxPool` | 1 | 0.00 s | 0.2% |
| **one run** | **57** | **2.15 s** | |

The 57 steps are the 57 nodes of the rewritten graph. The 47 convolutions take 98% of the time. The int8 rebuild
costs nothing while running, because it was folded away at load. To make a model faster you would change the
network (a smaller encoder, fewer channels) or the tile size, not the ONNX settings.

### 13.6 The whole thing in five lines

1. An ONNX file is a recipe (60 KB of operations wired by name) plus the numbers (24.6 MB of weights).
2. The road recipe is a U-Net: 1280 down to 40 and back, joining the two halves at every size, then a sigmoid.
3. onnxruntime rewrites the recipe at load: it computes the fixed parts once (the int8 rebuild) and fuses Conv + Relu.
4. So the int8 shrink saves disk and download, not memory: in memory the weights are float32 again.
5. Almost all of the time is convolution.

**Check your understanding.**
1. *Why does the server's onnxruntime hold 97.7 MB of float32 weights for a 24.6 MB file?*
   Answer: constant folding. The `Cast` -> `Mul` -> `Add` that rebuild each int8 tensor have only fixed inputs, so they
   are computed once at load and the float32 result is kept.
2. *The file has 47 `Conv` nodes, but the profiler shows 44 `FusedConv` and 3 `Conv`. Did 44 convolutions disappear?*
   Answer: no. Each of the 44 was merged with the `Relu` after it into one step. All 47 convolutions still run.

## 14. ONNX by hand: a tiny model you can check with a calculator

The road model has 24 million weights, so none of its numbers can be checked by hand. This section builds a model with
**nine**: one 3 x 3 filter on a 4 x 4 image, then a sigmoid. It goes through the same stages as the road model: export,
the file, onnxruntime, the int8 shrink, and the rewrite at load. All of it is in one script:

```
PYTHONPATH=. python docs/learn_onnx/tiny_onnx.py      (repo root; writes its files to outputs/tiny_onnx/)
```

Every output below is what that script printed *(run here)*.

### 14.1 The answer by hand, first

The image `X` (one channel, 4 x 4), the filter `K` (3 x 3) and a bias of -3. With no padding, the filter fits in four
places, so the output is 2 x 2. Each output pixel is: lay the filter on a 3 x 3 window of the image, multiply the
pairs, add them up, add the bias, then the sigmoid `1 / (1 + e^-v)`.

```
image X          filter K
0 1 0 0          0 1 0
1 1 1 0          1 2 1
0 1 0 0          0 1 0
0 0 0 0
```

The top-left output, worked fully:

```
window (rows 1-3, columns 1-3)   x   filter   =   pairs multiplied
0 1 0                                0 1 0          0 1 0
1 1 1                                1 2 1          1 2 1
0 1 0                                0 1 0          0 1 0
sum = 1 + 1 + 2 + 1 + 1 = 6;   plus the bias: 6 - 3 = 3;   sigmoid(3) = 1 / (1 + e^-3) = 0.9526
```

| Output pixel | Window of the image | Sum | + bias | Sigmoid |
|---|---|---|---|---|
| top-left | rows 1-3, columns 1-3 | 6 | 3 | **0.9526** |
| top-right | rows 1-3, columns 2-4 | 3 | 0 | **0.5** |
| bottom-left | rows 2-4, columns 1-3 | 3 | 0 | **0.5** |
| bottom-right | rows 2-4, columns 2-4 | 2 | -1 | **0.2689** |

A sum of exactly 3 lands on 0 after the bias, and the sigmoid of 0 is exactly 0.5: that is the edge case. The road
model does the same thing 47 times over, with 64 to 512 filters at a time, on a 1280 x 1280 tile.

### 14.2 PyTorch, the export, and onnxruntime

The script builds this as a PyTorch model (`Conv2d(1, 1, 3)` with `K` and -3 put in, then `Sigmoid`) and exports it
with the same `torch.onnx.export` call as the real export (section 2). Then onnxruntime runs the file with no PyTorch
involved:

```
A. PyTorch: [0.9526 0.5    0.5    0.2689]
C. onnxruntime: [0.9526 0.5    0.5    0.2689]
```

Both agree with the hand table, value for value. That is the parity check of section 3, on numbers you can see.

### 14.3 What is in the file

```
B. file: 389 bytes
  node Conv     in=['images', '0.weight', '0.bias'] out=['/0/Conv_output_0']
  node Sigmoid  in=['/0/Conv_output_0'] out=['probs']
  weight 0.weight                   FLOAT  [0.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 0.0]
  weight 0.bias                     FLOAT  [-3.0]
```

How to read it: two nodes and two weight tensors. The `Conv` reads the input `images` and the two weights, and writes
`/0/Conv_output_0`; the `Sigmoid` reads that name and writes `probs`. The filter is stored as the nine numbers of `K`,
row by row. The road file is the same kind of thing, with 275 nodes and 24.6 MB of weights instead of 2 nodes and 40
bytes.

### 14.4 The same file, built by hand without PyTorch

To show that the file really is just this, the script writes it a second time with `onnx.helper`, which only builds
the data structure. It has two `make_node` calls (`Conv`, `Sigmoid`) and two weight tensors (`W`, `B`), and no PyTorch:

```
D. built by hand: [0.9526 0.5    0.5    0.2689]
```

The same output. PyTorch is only one way to *write* an ONNX file; onnxruntime does not care who wrote it.

### 14.5 The int8 shrink, and what `Cast`, `Mul` and `Add` are

The script shrinks the file with the real `src/shrink.py`. It sets `min_elements=9` so that the 9-value filter is
shrunk; the real models use 16,384, which would leave this tiny filter alone. The 1-value bias stays float32.

```
E. shrunk nodes: ['Cast', 'Mul', 'Add', 'Conv', 'Sigmoid']
  weight 0.weight_quantized         INT8   [-128, 0, -128, 0, 127, 0, -128, 0, -128]
  weight 0.weight_scale             FLOAT  [0.007843138]
  weight 0.weight_zero_point        FLOAT  [1.003922]
  weight 0.bias                     FLOAT  [-3.0]
```

The filter is no longer stored as nine float32 numbers. It is stored as nine **int8** whole numbers plus two float32
numbers, a **scale** and an **offset** (stored under the name `..._zero_point`, see the naming trap below). Three new nodes, placed before the `Conv`, turn them
back into the filter every time the model runs:

- **`Cast`** changes the *type* of a number, not its value: the int8 `-128` becomes the float32 `-128.0`. It is needed
  because `Conv` only works on floats.
- **`Mul`** (multiply) multiplies every value by the scale, 0.0078431.
- **`Add`** adds the offset, 1.003922.

Together: **restored value = int8 x scale + offset**. The three different values of the filter, step by step, with the
scale and offset stored in the file *(run here, in float32)*:

| Stored int8 | after `Cast` | after `Mul` (x 0.0078431) | after `Add` (+ 1.003922) | The filter had |
|---|---|---|---|---|
| -128 | -128.0 | -1.003922 | **0.000000** | 0 |
| 0 | 0.0 | 0.000000 | **1.003922** | 1 |
| 127 | 127.0 | 0.996078 | **2.000000** | 2 |

**Where the scale and the offset come from** (`quantize_tensor`, `src/shrink.py:84-153`). Both are worked out from the
tensor's own smallest and largest weight.

*The scale* (`shrink.py:98` and `106`) is the size of one int8 step:

```
scale = (largest weight - smallest weight) / 255 = (2 - 0) / 255 = 0.0078431373
```

Why 255: an int8 holds -128 to 127, which is 256 different values, so there are 255 steps between the smallest and the
largest. 255 equal gaps stretch exactly across the whole range of the weights. Each tensor has its own scale, because
each has its own range *(computed with the code's formulas)*:

| Tensor | Range | Scale = range / 255 | Largest error (half a step) |
|---|---|---|---|
| tiny filter, 0 to 2 | 2.00000 | 0.0078431 | 0.0039216 |
| a filter from -1 to 3 | 4.00000 | 0.0156863 | 0.0078431 |
| the road model's biggest tensor, -0.09924 to 0.10233 | 0.20157 | 0.0007905 | 0.0003952 |

A tensor with small weights gets a fine scale, so rounding to the nearest step changes its weights less. The scale is
the number that decides how much the shrink can move a weight.

*The zero point and the offset* (`shrink.py:100` and `109-111`). When a weight is stored:

```
stored int8  q = round(weight / scale) + zero point
```

and the zero point is chosen so that the **smallest weight lands on -128**, the bottom of int8:

```
zero point = round(-min / scale) - 128
```

To read a weight back, reverse the storing:

```
restored weight = (q - zero point) x scale
                = q x scale  -  zero point x scale
                     |               |
                    Mul     offset = -zero point x scale  --> Add
```

So the offset is not a separate idea: it is what is left over when you undo the zero point. `Mul` does `q x scale` and
`Add` adds the offset.

> **In layman's terms:** you measure a table's length in "steps" counted from a chalk mark on the floor. The zero point
> says which step number the chalk mark is. To get the real length back from your step count, subtract the chalk
> mark's step number, then multiply by the step size.

Three examples, with the code's own formulas *(run here)*:

| Weights | Min | Scale | Zero point = round(-min / scale) - 128 | Offset = -zero point x scale | int8 stored |
|---|---|---|---|---|---|
| tiny filter: 0, 1, 2 | 0 | 0.0078431 | round(0) - 128 = **-128** | 128 x 0.0078431 = **1.003922** | -128, 0, 127 |
| -1, 0, 1, 3 | -1 | 0.0156863 | round(63.75) - 128 = **-64** | 64 x 0.0156863 = **1.003922** | -128, -64, 0, 127 |
| -0.5, 0, 0.5 | -0.5 | 0.0039216 | round(127.5) - 128 = **0** | 0 x 0.0039216 = **0** | -128, 0, 127 |

How to read it:
- In every row the smallest weight is stored as -128 and the largest as 127. That is what the zero point is for.
- The real value 0 is stored as the zero point itself (-128, -64 and 0 in the three rows). That is why it has that name.
- Rows 1 and 2 give the same offset, 1.003922, only because 128 x 0.0078431 = 64 x 0.0156863. It is a coincidence of
  those two ranges, not a fixed number.
- Row 3 is symmetric around 0, so no shift is needed and the offset is 0.

**Why it is not always exact.** The zero point has to be a whole number, so it is rounded, and the shift can be off by up
to half a step. In row 2 the exact value would be 63.75 - 128 = -64.25, rounded to -64. That is why -1 comes back as
-1.0039 and 3 as 2.9961, not exactly -1 and 3. Only when `-min / scale` is already a whole number, as with a minimum of
0, does the smallest weight come back exactly.

**A naming trap.** In the file the tensor is called `0.weight_zero_point`, but it holds the **offset** (1.003922), not
the zero point (-128): the code stores `-zero_point * scale_value` under that name (`shrink.py:109-111`). When you read
that tensor in a printout, it is the number the `Add` node uses.

The 1s of the filter cannot be stored exactly: 1 lies halfway between two steps, so it becomes **1.003922**, off by
0.0039, half a step. The output therefore moves a little. Worked by hand with the restored filter
*(run here)*:

```
top-left    : 4 x 1.003922 + 1 x 2 - 3 = 3.0157  -> sigmoid 0.9533   (was 0.9526)
top-right   : 1 x 1.003922 + 1 x 2 - 3 = 0.0039  -> sigmoid 0.501    (was 0.5)
bottom-right: 2 x 1.003922 - 3         = -0.9922 -> sigmoid 0.2705   (was 0.2689)
```

onnxruntime on the shrunk file:

```
  shrunk output: [0.9533 0.501  0.501  0.2705]
```

The same numbers. This is the cost of the shrink in miniature: every weight is off by at most half a step, and the
output moves a little. On the road model (section 5) it moved the IoU by 0.0006.

> **In layman's terms:** to save space you write each price as a whole number of 5-cent coins, plus one base price for
> the whole list. To read a price back you take the count as a number (`Cast`), multiply it by 5 cents (`Mul`), and
> add the base price (`Add`). A price that falls between two coins comes back rounded to the nearest one.

**Why do Cast, Mul and Add at all?** To make the **file** smaller; nothing else changes.

- *The problem.* A weight is normally stored as a float32, 4 bytes. The road model has about 24.4 million weights, so
  its file is 97.7 MB, and the four production models together about 391 MB. An int8 takes 1 byte, so storing the
  weights as int8 makes the file about a quarter of the size.
- *The catch.* `Conv` only works on float32 weights, and the int8 numbers are not the weights anyway: they are step
  counts (-128, 0, 127 in the tiny filter). So the file has to carry the instructions to turn them back into the real
  weights before `Conv` uses them. Those instructions are `Cast`, `Mul` and `Add`.

```
stored in the file:   int8 numbers (1 byte each) + one scale + one offset per tensor
                          |
     Cast  ------------>  the same numbers as float32        (Conv needs floats)
     Mul (x scale) ---->  stretched back to the real range
     Add (+ offset) --->  shifted back to the real position
                          |
                          v
     the weights, almost exactly as trained  ---->  Conv
```

So `Cast`, `Mul` and `Add` are not part of the model's maths. They are the **unpacking instructions** that travel with
the compressed weights.

> **In layman's terms:** like zipping a file to send it. The zip is smaller, but the receiver has to unzip it before
> using it. `Cast`, `Mul` and `Add` are the unzip, written into the file itself.

What it gains and what it costs, from the measurements in sections 5 and 13:

| | Full file (float32) | Shrunk file (int8) |
|---|---|---|
| Road file size | 97.7 MB | **24.6 MB** (3.97 times smaller) |
| Road IoU on 32 val tiles | 0.6520 | 0.6515 (-0.0006) |
| Memory in the server (one model, Docker) | 0.70 GiB | 0.87 GiB: more, not less |
| Time per request (one model, Docker) | 2.18 s | 2.18 s |

The saving is only in **storing and moving** the file: the upload to ClearML, the download to deploy, and the server
image (the server's Dockerfile copies the whole `models/` folder into it). Once onnxruntime loads the file, it unzips
everything once (14.6) and works in float32 again.

Why these three steps and not something else:
- *Why not ONNX's own `DequantizeLinear`?* The comment in `src/shrink.py` (line 116) says it is "surprisingly slow in
  OnnxRuntime". I did not measure that.
- *Why not run the whole model in int8?* That exists, but it is a different technique: it changes the arithmetic of
  every `Conv` and can change the results more. This shrink only compresses the **storage**; all the maths still runs
  in float32.
- *Why only tensors of at least 16,384 values?* Each shrunk tensor adds three nodes plus a scale and an offset. For a
  small tensor (a bias of 64 values, say) that costs more than it saves. The 13 tensors the shrink leaves alone in the
  road model hold only 0.14% of its weights (section 5).
- *Why do it, if it does not save memory?* `src/shrink.py` is copied unchanged from `chisel-pipeline-convert`, so new
  models are packaged the same way as the ones already deployed.

### 14.6 What onnxruntime does to it at load

The same rewrite as in section 13.3, at the server's level (`ORT_ENABLE_ALL`), on the shrunk tiny file:

```
F. nodes after the rewrite: ['FusedConv']
  weight 0.weight_add_tensor        FLOAT  [0.0, 1.003922, 0.0, 1.003922, 2.0, 1.003922, 0.0, 1.003922, 0.0]
  weight 0.bias                     FLOAT  [-3.0]
```

How to read it:
- **Five nodes became one.** `Cast`, `Mul` and `Add` only ever see fixed numbers, so onnxruntime worked them out once
  (constant folding) and stored the result as one float32 tensor, `0.weight_add_tensor`. Its values are the restored
  filter of the table in 14.5, with the 1s as 1.003922. Then it merged `Conv` and `Sigmoid` into one `FusedConv` step.
- **The int8 numbers are gone** from what onnxruntime holds: in memory, the shrunk filter is float32 again. That is
  exactly what happens to the road model's 41 tensors, and why the shrink saves disk but not memory (section 13.4).

**Check your understanding.**
1. *A filter's values run from -1 to 3. What are the scale and the offset?*
   Answer: scale = (3 - (-1)) / 255 = 0.015686. Zero point = round(1 / 0.015686) - 128 = round(63.75) - 128 = -64.
   Offset = 64 x 0.015686 = 1.003922 *(checked with the code's own formula)*. Note what the rounding of the zero point
   does: -1 is stored as -128 and comes back as -128 x 0.015686 + 1.003922 = **-1.0039**, half a step off. Only when
   the minimum is 0, as in the tiny filter, does it come back exactly.
2. *Why does the shrunk tiny model give 0.501 at the top-right and not 0.5?*
   Answer: the 1 of the filter is stored as 1.003922, so the sum is 3.0039 instead of 3. After the bias that is 0.0039,
   not 0, and the sigmoid of 0.0039 is 0.501.
3. *If disk space and download time did not matter, would you need `Cast`, `Mul` and `Add`?*
   Answer: no. You would ship the full float32 file, which needs no unpacking. It scores the same (0.6520 against
   0.6515) and, in the Docker measurement, used less memory.
4. *A tensor has weights from 0 to 4. What are the scale, the zero point and the offset?*
   Answer: scale = 4 / 255 = 0.0156863; zero point = round(0 / 0.0156863) - 128 = -128; offset = 128 x 0.0156863 =
   2.007843. A weight of 0 is stored as -128 and comes back as -128 x 0.0156863 + 2.007843 = 0.
