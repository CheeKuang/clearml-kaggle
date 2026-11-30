## What this guide covers

Every training run of the pipeline is a **ClearML Task** on app.clear.ml. The Task records everything needed to
understand and repeat the run: the code version, every setting, the data, the random seed, the environment, the
metrics, and the files it produced, including the model that goes to production.

This guide shows **where each of those is in the ClearML web UI**, using a real run as the example:
`train_road` of pipeline run `1df9efde769f4697952ad6467bd91cc8` (30 Oct 2026), the road model now in production.

| | |
|---|---|
| Task | `train_road`, id `c4095fb67fe54431b561e00a70568a6e` |
| Link | app.clear.ml/projects/62419459d21e4f0e9491dd5bbdf4a1b6/tasks/c4095fb67fe54431b561e00a70568a6e |
| Ran on | Kaggle agent `49a8ecab1846:gpu0` (Tesla T4), 07:38 to 07:52 UTC |
| Result | best val IoU 0.445; IoU of the production (shrunk) file through the server's path 0.460 |

## 1. Finding a run

There are three ways in.

**From the Pipelines page (most runs).** Left sidebar → **Pipelines** → `gated-training-per-class` → pick the run by
date. The graph shows every step (`domain_check`, `serve_gate_pre`, `train_<class>`, `serve_gate_post`); click a step,
then **Full details**. Pipeline steps live in a hidden sub-project
(`chisel-segmentation/.pipelines/gated-training-per-class`), so they do **not** appear in the normal
`chisel-segmentation` experiments table.

**By id.** Paste a Task id (for example `c4095fb67fe54431b561e00a70568a6e`) into the search box at the top of the UI.

**From a model in production.** Every `models/<class>.onnx` on the Chisel server has a `models/<class>.onnx.json`
next to it. Its `source.task_id` (and `source.task_url`) is the training Task that made the file; see section 6.

Every step of one pipeline run carries the tag `pipe: <pipeline id>`, so filtering by that tag lists them together.

## 2. The Task page, tab by tab

### EXECUTION: which code, which packages

| Field | `train_road` | Why it matters |
|---|---|---|
| Repository | `https://github.com/CheeKuang/clearml-kaggle.git` | where the code came from |
| Branch / commit | `refactor/layout` @ `538d1718eb0ee73bc81361fb220c54e599bd711f` | the exact code version |
| Uncommitted changes | empty | a non-empty diff means the run used code that is not in git |
| Script | `-m src.training.train`, working directory `.` | the entry point |
| Installed packages | 950 pinned packages, e.g. `torch==2.14.1`, `lightning==2.6.6`, `segmentation_models_pytorch==0.6.0`, `onnx==1.18.0`, `onnxruntime==1.31.1`, `clearml==2.1.12` | an agent that reruns the Task installs exactly these |

### CONFIGURATION → HYPERPARAMETERS: the settings

The Task has several parameter sections. **Read `Resolved` to know what the run used.**

| Section | What it is | Edit it? |
|---|---|---|
| **Resolved** (78 fields) | every final setting of the run, one field each | no: display only |
| **Run** (15 fields) | facts the config cannot tell: data and weight hashes, tile counts, device, file hashes | no: display only |
| **Overrides** (23 fields) | the settings a clone may change (`clearml.tunable` in `conf/config.yaml`) | **yes**: the only section a clone reads back |
| Args, Hydra | technical entries written by ClearML and Hydra | no; ignore |

**Overrides is not the truth of what ran.** A clone inherits the value of every Override from its base Task and only
the values that differ are applied. On `train_road`, Overrides shows `loss = road` but still `loss.bce_weight = 0.5`
(inherited, not applied); Resolved shows the `0.3` that was used, from `conf/loss/road.yaml`.

**Resolved** for `train_road` (a selection):

| Group | Fields |
|---|---|
| Model | `model.arch = Unet`, `model.encoder_name = resnet34`, `model.encoder_weights = imagenet`, `pretrain.source = smp`, `model.classes = 1`, `model.decoder_channels = [256, 128, 64, 32, 16]` |
| Training | `train.epochs = 1`, `train.batch_size = 4`, `train.patience = 8`, `train.amp = true`, `train.deterministic = true`, `seed = 42` |
| Optimiser | `optimizer.name = AdamW`, `optimizer.lr = 0.0003`, `optimizer.weight_decay = 0.0001` |
| Loss | `loss.bce_weight = 0.3`, `loss.dice_weight = 0.7`, `loss.pos_weight = 3.0` |
| Augmentation | `augment.hflip = 0.5`, `augment.vflip = 0.5`, `augment.rot90 = true` |
| Data | `data.clearml_dataset_id = a81522ab52b945e4ba875779569e6ea7`, `data.classes.road = [3]`, `data.divide_by = 255.0`, `data.splits.train = train`, `data.splits.val = val` |
| Threshold sweep | `sweep.tta = ['none', 'flip', 'd4']`, `sweep.thresholds.start = 0.3`, `.stop = 0.7`, `.step = 0.05`, `sweep.metric = iou` |
| Export | `export.onnx.size = 1280`, `export.onnx.shrink.method = integer_weights`, `export.onnx.shrink.ir_version = 8`, `export.onnx.validate.tiles = 32` |

**Run** for `train_road` (all fields):

| Field | Value |
|---|---|
| `train_tiles` / `val_tiles` | 1335 / 334 |
| `train_sha256` | `a787fe78edc853a8571a0adec1df643928507a9996926e25c9b8a067cf539d53` |
| `val_sha256` | `97b0286b3d1119467d0e21670a55d135dd1870e52599cfba69c1be5ba0f9b1b0` |
| `split` | not recorded (dataset made before `split.json`); see the per-split sha256 |
| `steps_per_epoch` | 333 |
| `model_params` | 24,436,369 |
| `encoder_init_sha256` | `ea3c2233b863181ed0d6e7e5e671f0894f517c95aab5a22613499f1710192172` (the pretrained starting weights) |
| `model_init_sha256` | `b05d6c4ad7933cb588205114cb3b7ba2a2871cab503c6a8cf9b70adc8e52ec70` (the whole model before training) |
| `scheduler` | `CosineAnnealingLR(T_max=1)` |
| `device` / `gpu` / `precision` | `cuda:0` / `Tesla T4` / `16-mixed` |
| `onnx_sha256` | `040b7c079dbbb182b2bdb97c3189b1e763f431e6ba90886c70d1971f4a354cb5` (full ONNX) |
| `onnx_shrunk_sha256` | `65a88cebd6530393bfb47b129a449bcd37d93c227f281908a3923e8e14735c89` (the production file) |

The two data hashes cover every image and mask of each split (file name and content). Two runs with the same
`train_sha256` trained on exactly the same files. Datasets made with the current `src.data.prepare` also carry a
`split.json` (method, `val_frac`, seed), shown as `split.*` fields.

### CONFIGURATION → CONFIGURATION OBJECTS

`resolved_config` holds the same final config as one YAML text (handy to copy). `OmegaConf` is an automatic copy
from ClearML and can be ignored.

### ARTIFACTS: the files

| Artifact | Size | What it is |
|---|---|---|
| `onnx_shrunk` | 24.6 MB | **the file for production** (int8 weights), deployed as `models/road.onnx` |
| `onnx_meta` | 1 KB | the info file, deployed as `models/road.onnx.json` (threshold, task id, commit, file hashes) |
| `onnx` | 97.7 MB | the full-precision ONNX file |
| `best_checkpoint` | 294 MB | the Lightning checkpoint of the best epoch |
| `metadata` | 375 KB | `metadata.json`, the complete offline record (section 7) |
| `resolved_config` | 2 KB | the final config as YAML |
| `hydra_snapshot` | 3 KB | Hydra's own record of the config and command-line overrides |

Under **Output models** the checkpoint also appears as the model `train_road - best`.

### SCALARS: the metrics

| Plot | Series | Meaning |
|---|---|---|
| `train` | `loss`, `lr` | training loss and learning rate, per epoch |
| `val` | `loss`, `iou`, `f1`, `precision`, `recall` | validation loss, IoU, F1, precision and recall, per epoch (`val/iou` picks the best checkpoint; precision and recall exist in runs made after 11 Nov 2026) |
| `sweep/iou` | `none`, `flip`, `d4` | IoU per threshold (x axis: threshold x 100) for each test-time augmentation |
| `sweep/precision_recall (<tta>)` | `precision`, `recall` | the trade-off at the best augmentation: a higher threshold raises precision and lowers recall (new runs) |
| `:monitor:gpu`, `:monitor:machine` | GPU and machine usage | recorded by ClearML automatically |

The **summary table** at the top of SCALARS holds the single values:

| Value | `train_road` | Meaning |
|---|---|---|
| `best_val_iou` | 0.4446 | best validation IoU during training |
| `sweep_best_iou` / `sweep_best_threshold` | 0.5222 / 0.70 | best row of the sweep (any TTA) |
| `sweep_best_threshold_road` | 0.70 | best threshold for the class |
| `sweep_best_f1` / `sweep_best_precision` / `sweep_best_recall` | | the same best row of the sweep (new runs) |
| `onnx_iou` | 0.4583 | full ONNX file, through the server's pre/post-processing, 32 val tiles |
| `onnx_shrunk_iou` | 0.4598 | the production file, same tiles and threshold |
| `onnx_shrunk_iou_drop` | -0.0015 | what shrinking cost (negative = nothing) |
| `onnx_shrunk_precision` / `onnx_shrunk_recall` / `onnx_shrunk_f1` | | the production file's precision, recall and F1 on the same tiles (new runs). Since 11 Nov 2026 `onnx_*` scores tiles at their own scale (`export.onnx.validate.scale`); earlier runs letterboxed them to 1280 px |

### PLOTS and DEBUG SAMPLES

**PLOTS** has the sweep table `sweep / tta x threshold`: one row per test-time augmentation and threshold with IoU and
F1. **DEBUG SAMPLES** has `val/samples_road`: a validation image per epoch, prediction in red, ground truth in green.

### CONSOLE and INFO

**CONSOLE** is the full log. Lines starting with `[run]` repeat the Run fields; `[export]` shows the ONNX parity
check and the server-path IoU. A warning about non-deterministic operations is expected on a GPU. **INFO** shows the
status, the worker, and start and end times.

## 3. Reproducibility checklist: where each answer is

| Question | Where |
|---|---|
| Which code? | EXECUTION → commit (and Uncommitted changes) |
| Which package versions? | EXECUTION → Installed packages |
| How many epochs, which batch size? | Hyperparameters → Resolved → `train.epochs`, `train.batch_size` |
| Which loss and weights? | Resolved → `loss.bce_weight`, `loss.dice_weight`, `loss.pos_weight` |
| Which optimiser and learning rate? | Resolved → `optimizer.*`; Run → `scheduler`; SCALARS → `train / lr` |
| Which augmentation? | Resolved → `augment.*` |
| Which model and pretrained weights? | Resolved → `model.*`, `pretrain.source`; Run → `encoder_init_sha256` |
| Which dataset version? | Resolved → `data.clearml_dataset_id` |
| Which exact training and validation tiles? | Run → `train_tiles`, `train_sha256`, `val_tiles`, `val_sha256` |
| How was the train/val split made? | Run → `split.*` (datasets with `split.json`) |
| Which random seed? Deterministic? | Resolved → `seed`, `train.deterministic` |
| Which hardware? | Run → `device`, `gpu`, `precision` |
| How good is it? | SCALARS → `val/iou`; summary → `best_val_iou`, `onnx_shrunk_iou` |
| Which threshold does the server use? | summary → `sweep_best_threshold_<class>`; artifact `onnx_meta` → `threshold` |
| Which file went to production? | Run → `onnx_shrunk_sha256`; artifact `onnx_shrunk` |

## 4. Comparing runs

**Experiments table.** Open a project (or a pipeline run's step list), click the column settings and add any
hyperparameter (for example `Resolved/loss.pos_weight` or `Run/train_sha256`) or metric (for example
`val/iou`) as a column. Sort and filter on it.

**Compare.** Tick two or more Tasks → **Compare**. The DETAILS, HYPERPARAMETERS and SCALARS views show them side by
side and highlight the differences, for example a different commit or `train_sha256`.

## 5. Reproducing a run

1. Open the Task → right-click (or the menu) → **Clone**. The clone keeps the commit, the Overrides and the package list.
2. Right-click the clone → **Enqueue** → queue `kaggle`. A Kaggle agent must be running (`kaggle/README.md`).
3. When it finishes, **Compare** it with the original.

What to expect: with the same settings the result matches. Vegetation was trained in two separate pipeline runs on
30 Oct and gave identical numbers (val IoU 0.5853, server-path IoU 0.6147 / 0.6139, threshold 0.40). On a GPU some
operations have no deterministic version, so in general expect near-identical results; on the Mac two runs gave
bit-identical weights.

To change something, edit **Overrides** on the clone before enqueuing (only those keys are applied), then check
**Resolved** on the finished run.

## 6. From a production model back to its run

On the Chisel server, open `models/<class>.onnx.json`:

```json
"source": {
  "task_id": "c4095fb67fe54431b561e00a70568a6e",
  "task_url": "https://app.clear.ml/projects/62419459d21e4f0e9491dd5bbdf4a1b6/tasks/c4095fb67fe54431b561e00a70568a6e/output/log",
  "commit": "538d1718eb0ee73bc81361fb220c54e599bd711f",
  "uncommitted_changes": false
},
"files": {
  "onnx_shrunk": {"file": "shrunk/road.onnx", "sha256": "65a88ceb...", "bytes": 24623542}
}
```

1. Open `task_url` (or search for `task_id`).
2. Check that the file has not been swapped: `shasum -a 256 models/road.onnx` must equal `files.onnx_shrunk.sha256`
   and the Task's Run → `onnx_shrunk_sha256`.

## 7. `metadata.json`: the offline record

The `metadata` artifact (download it from ARTIFACTS) holds everything above in one file, so a run can be audited
without ClearML:

| Key | Contents |
|---|---|
| `clearml` | task id, project, name, link, git script info |
| `git` | commit and `git status` of the agent's checkout |
| `config`, `hydra_overrides` | the full final config, and the command-line overrides |
| `versions` | Python, platform, torch, CUDA, GPU name, every installed package |
| `data`, `split` | per split: tile count, combined sha256 and the sha256 of **every file**; `split.json` if present |
| `run` | the Run fields |
| `checkpoint` | file name, sha256, best epoch, best val IoU |
| `sweep`, `inference_defaults` | the full sweep table, best TTA and threshold (also per class) |
| `onnx` | name, sha256 and size of the full and the shrunk ONNX file |
| `preflight`, `frozen_utc` | data-gate results (when it ran inside the Task), time of writing |

The per-file hashes in `data` answer "which file changed?" when two `train_sha256` values differ.

## 8. The same from Python

```python
from clearml import Task

t = Task.get_task(task_id="c4095fb67fe54431b561e00a70568a6e")
p = t.get_parameters()
print(p["Resolved/train.epochs"], p["Resolved/loss.bce_weight"], p["Run/train_sha256"])
print(t.get_reported_single_values())                 # best_val_iou, onnx_shrunk_iou, ...
print(t.data.script.version_num)                      # git commit
model = t.artifacts["onnx_shrunk"].get_local_copy()   # the production file
meta = t.artifacts["metadata"].get_local_copy()       # metadata.json
```

## 9. Limits

- **Overrides can mislead.** It lists inherited values that were not applied; always read Resolved.
- **The deploy step itself is not a Task.** Copying files to the server is manual; the info file and sha256 are what
  link the server back to the run.
- **Old datasets** (made before `split.json`) show `split = not recorded`; their per-split sha256 still pins the files.
- **GPU runs** are near-identical rather than guaranteed bit-identical.
