# The Chisel pipeline, start to end

## 0. How to read this

This document follows **one road crop** from a satellite photo on disk to a coloured road mask returned by the
Chisel server. Every stage has the same shape:

1. **What happens** (the mechanism: who runs it, on which machine, where the data is).
2. **In layman's terms** (an everyday version you can pass on).
3. **The code**, in small blocks, each labelled with its file, its lines, and when it runs.
4. **What is fixed and where** (config, hardcoded, or from the data).
5. **Why this and not the obvious alternative.**
6. **Try it** (a few minutes, with what you should expect to see).
7. **Check your understanding** (a question, then the answer).

Other docs go deeper on single parts; this one is the map that ties them together:
`CONFIG_TO_TRAIN.md` (Hydra in detail), `GATES_EXPLAINED.md` (every gate's maths), `GUIDE.md` (the handbook),
`CHISEL_SERVER_CHANGES.md` (what was changed in the server).

**Where the numbers come from.** Numbers marked *(run here)* were produced by running your code on your files while
writing this (2026-11-23). Numbers marked *(earlier run)* come from your past ClearML runs and notes, not re-run
for this document.

### The running example

| What | Value |
|---|---|
| Class | **road** (OpenEarthMap id `4`), config `data=oem_road`, `loss=road` |
| Model | **Unet + resnet34**, ImageNet-pretrained encoder |
| Source photo | `data/OpenEarthMap_wo_xBD/aachen/images/aachen_10.tif`: 1000 x 1000 px at **0.5 m** per pixel *(run here)* |
| The crop we follow | `aachen_10_0_417.png` in `data/oem_416/train/` |
| That crop | 416 x 416 px, RGB uint8; mask ids present `2 3 4 5 7 8`; **5,568 road pixels = 3.2 %** *(run here)* |
| ClearML Dataset | `oem-416`, id `e74887ff0d2e48879d8fb83a935f51c5` (7,867 train crops, 1,264 val crops) |

You will see this crop turn into: a tensor, a training sample, part of a checkpoint, part of a threshold decision,
an ONNX file, an int8 file, and finally pixels on the Chisel map.

---

## 1. The whole picture

```
YOUR MAC
  A  prepare_oem       photos -> data/oem_416/ (416 px crops, 0.6 m)
  B  upload            data/oem_416/ ───────────────> ClearML Dataset "oem-416"
  C  Hydra config      conf/ -> cfg (read by every script, on every machine)
  D  pipeline.py       creates the pipeline ────────> ClearML: 5 steps (3 gates, train_road, serve_gate_post), each a CLONE
                                                           │ queue "kaggle"
KAGGLE GPU AGENT (pulls each step from the queue)          ▼
  E  init_clearml      Overrides on the clone -> Hydra config (data=oem_road, loss=road)
  F  gates             domain / label / serve_pre                (exit 2 = stop here)
  G  train_road        Dataset -> TileDataset -> Unet/resnet34 -> best.ckpt
  H  sweep             13 thresholds x 3 TTA -> threshold (TTA "none")
  I  export            road.onnx -> int8 shrunk/road.onnx -> server-path IoU
                       artifacts onnx_shrunk + onnx_meta ───> ClearML
  J  serve_gate_post   all trained models together, inside 14 GiB (16 GiB request - 2 GiB margin)

CHISEL SERVER
  K  deploy            onnx_shrunk -> models/road.onnx, onnx_meta -> models/road.onnx.json
  L  request           PNG crop -> 1280 px tiles -> 4 models -> one class per pixel -> areas
```

**Who runs what:**

| Machine | Runs | Never runs |
|---|---|---|
| Your Mac | data preparation, upload, *launching* the pipeline (`--dry-run` to preview) | the training itself (unless `--local --steps-local`) |
| ClearML server | stores Tasks, settings, Datasets, artifacts, the queue | any code |
| Kaggle agent | every pipeline step: it clones the code from GitHub at the base Task's commit, installs packages, runs the script | your uncommitted local changes |
| Chisel server | inference on requests, with the ONNX files in `models/` | PyTorch, training, ClearML |

> **In layman's terms:** your Mac is the office that writes the work orders. ClearML is the noticeboard where work
> orders and finished products are pinned. The Kaggle agent is a worker in another building who takes a work order
> off the board, does the job and pins the result back. The Chisel server is the shop that sells the finished
> product.

**New words:**
- **Task**: one recorded run in ClearML (its code commit, settings, logs, output files).
- **Base Task**: a Task used only as a template. Pipelines *clone* it and change a few settings.
- **Agent**: a program (`clearml-agent`) on a GPU machine that waits on a **queue** (a named to-do list on the
  ClearML server) and runs whatever Task lands in it.
- **Artifact**: a file attached to a Task (for example `onnx_shrunk`).
- **Gate**: a check step that stops the pipeline (exit code 2) when the data or the models are not fit to continue.

**Check your understanding.** *If you edit `src/training/train.py` and launch the pipeline without committing, does
the agent use your edit?*
Answer: **No.** Every step is a clone of a base Task registered **earlier**. The agent checks out that base Task's
commit and applies the uncommitted diff recorded **when it was registered**. An edit you make afterwards is in
neither, so the agent never sees it (`GUIDE.md` 2.4, rules 1-2: push, then register again). A brand-new, untracked
file is never in a diff at all; `init_clearml` warns about those under `src/` or `conf/`
(`src/common/clearml_utils.py:153-155`). `CLEARML_STEP_BY_STEP.md` lesson 1 shows what a Task records.

---

## 2. Stage A: preparing the data (`src/data/prepare_oem.py`)

### What happens

On your Mac. It reads every OEM photo and its label image, **resamples** both to 0.6 m per pixel, cuts them into
**416 x 416 crops**, and puts whole **regions** (cities) into either `train/` or `val/`.

```
data/OpenEarthMap_wo_xBD/aachen/images/aachen_10.tif   (1000 x 1000, 0.5 m)
data/OpenEarthMap_wo_xBD/aachen/labels/aachen_10.tif   (OEM ids 0..8)
        │ resample x 0.833  (0.5 / 0.6)
        ▼
833 x 833 px  ──cut──>  aachen_10_0_0.png   aachen_10_0_417.png   aachen_10_417_0.png   aachen_10_417_417.png
                        (in train/images and train/masks: aachen is not a val region)
```

> **In layman's terms:** the photos come from different cameras at different zoom levels. We print them all at the
> same zoom the shop's customers use, then cut them into equal tiles, and keep whole cities aside for the exam so the
> model cannot pass by remembering a neighbourhood it already saw.

### The code

**Block 1: pixel size from the georeference.** `src/data/prepare_oem.py:54-57`, called once per photo by
`read_tile` (line 102).

```python
def gsd_from_transform(a: float, e: float, geographic: bool) -> float:
    return abs(e) * METRES_PER_DEGREE if geographic else abs(a)
```

`aachen_10.tif` has a projected CRS with `a = 0.5`, `e = -0.5`, so its pixel size is **0.5 m** *(run here)*.

**Run it** (repo root, `PYTHONPATH=. python`):

```python
import rasterio
from src.data.prepare_oem import gsd_from_transform
with rasterio.open("data/OpenEarthMap_wo_xBD/aachen/images/aachen_10.tif") as s:
    print(s.width, s.height, s.res, gsd_from_transform(s.transform.a, s.transform.e, s.crs.is_geographic))
```

Output *(run here)*:

```
1000 1000 (0.5, 0.5) 0.5
```

**Block 2: the resample factor.** `src/data/prepare_oem.py:168-169`, inside the main loop.

```python
factor = gsd / a.gsd                               # 0.5 m source at 0.6 m target -> 0.833
img, lab = resample(img, factor, nearest=False), resample(lab, factor, nearest=True)
```

`resample` (lines 70-77) uses `INTER_AREA` to shrink the photo and `INTER_NEAREST` for the mask, so ids stay ids
(a blend of road `4` and tree `5` must never become `4.5`). 1000 px x 0.833 = **833 px**.

**Block 3: where the crops start.** `src/data/prepare_oem.py:60-67`, line 171 calls it once for rows and once for
columns.

```python
def crop_starts(n: int, size: int, sliver: float = 0.1) -> list[int]:
    if n < size:
        return []
    k = n // size if n % size <= sliver * size else -(-n // size)
    return [0] if k <= 1 else np.linspace(0, n - size, k).round().astype(int).tolist()
```

**Block 4: write each crop.** `src/data/prepare_oem.py:177-184`.

```python
for y in ys:
    for x in xs:
        name = f"{ip.stem}_{y}_{x}.png"                      # aachen_10_0_417.png
        Image.fromarray(img[y:y + a.crop, x:x + a.crop]).save(out / split / "images" / name)
```

The file name carries the **scene** (`aachen_10`) and the crop's top-left corner (`y=0`, `x=417`). The test-set leak
check (the worked example in Stage F) depends on that name.

### Worked example: `crop_starts` by hand (crop size 416, sliver 10 % = 41.6 px)

Steps: (1) `n // 416` and `n % 416`; (2) if the leftover is at most 41.6 px, use `n // 416` crops and drop the
leftover, otherwise use one more crop (they then overlap); (3) spread the starts evenly from 0 to `n - 416`.

| n (px after resampling) | n // 416, n % 416 | Rule | Crops | Starts *(run here)* |
|---|---|---|---|---|
| **833** (aachen_10) | 2, 1 | leftover 1 <= 41.6: drop it | 2 | `[0, 417]`: pixel 416 is in no crop |
| 832 | 2, 0 | exact | 2 | `[0, 416]` |
| 850 | 2, 18 | 18 <= 41.6: drop it | 2 | `[0, 434]`: columns 416..433 are in no crop |
| 1000 | 2, 168 | 168 > 41.6: one more crop | 3 | `[0, 292, 584]`: neighbours overlap 124 px |
| 400 | n < 416 | too small | 0 | `[]`: the photo is skipped (`skipped_small`) |

Edge cases worth knowing: at 833 px one column and one row of pixels never reach a crop. At 850 px the 18 leftover
pixels become a strip between the two crops (416 + 434 = 850: `0..415` and `434..849`, so columns 416..433 are
unused). Both are "leftovers under a sliver are dropped", as the docstring says.

**Run it** (repo root, `PYTHONPATH=. python`):

```python
from src.data.prepare_oem import crop_starts
for n in (833, 832, 850, 1000, 400, 1248):
    print(n, crop_starts(n, 416))
```

Output *(run here)*:

```
833 [0, 417]
832 [0, 416]
850 [0, 434]
1000 [0, 292, 584]
400 []
1248 [0, 416, 832]
```

### What is fixed and where

| Setting | Value | Where |
|---|---|---|
| Target pixel size | 0.6 m | command line `--gsd`, default at `prepare_oem.py:132` |
| Crop size | 416 px | `--crop`, default at line 133 |
| Split | whole regions, 15 % of regions to val, seed 42 | `--split`, `--val-frac`, `--seed` (lines 134-136) |
| Sliver | 10 % of a crop | hardcoded default of `crop_starts` (line 60) |
| Plausible pixel size | 0.05-2.0 m, else stop | hardcoded (line 165) |
| Source pixel size | 0.5 m for aachen | **from the data** (the GeoTIFF transform) |

Your result *(from `data/oem_416/split.json`)*: 2,113 train photos -> 7,867 crops, 343 val photos -> 1,264 crops,
231 photos skipped as too small, 11 val regions (baybay, bielefeld, christchurch, ..., vienna). Road (id 4) is
**7.05 %** of train pixels and 6.42 % of val pixels.

> Note a mismatch: `conf/loss/road.yaml` line 1 says road is "~2.4 % of train pixels". On `oem_416` it is 7.05 %.
> The 2.4 % probably dates from LoveDA. The loss weights still make sense (road is thin and rare), but the comment
> is out of date.

### Why this and not the obvious alternative

- **Why resample instead of using the photos as they are?** The Chisel web app exports crops at about 0.55-0.6 m per
  pixel whatever the zoom (`prepare_oem.py:13-15`). A model trained at 0.3 m sees roads twice as wide as in
  production and misses the thinner ones.
- **Why split by region and not at random?** In OEM every region is in both the official train and val lists, so
  neighbouring crops of one city land on both sides. Val IoU then measures memory of that city, not generalisation
  (`prepare_oem.py:17-19`).
- **Why 416 and not 512?** 416 keeps 91 % of the photos; at 512 only 75 % are big enough after resampling
  (`--crop` help text, line 133).

### Try it (2 minutes)

```bash
python -m src.data.prepare_oem --limit 20 --out /tmp/oem_try
```

Output *(run here, 2026-11-23)*:

```
3838 images, 2687 with a label (1151 skipped: no label)
train: 15 tiles -> 54 crops; pixel share per id 0..8: 0.001 0.065 0.154 0.202 0.095 0.102 0.003 0.128 0.251
val: 3 tiles -> 12 crops; pixel share per id 0..8: 0.000 0.000 0.163 0.264 0.112 0.222 0.000 0.123 0.115
skipped 2 tiles smaller than one crop after resampling; 0 tiles with ids >= 9
written to /tmp/oem_try
```

How to read it: 1,151 images have no label (the unlabeled OEM test set and xBD tiles) and are skipped. `--limit 20`
took 20 labelled photos: 15 train, 3 val, 2 too small. The pixel shares are in id order, so road (id 4) is the fifth
number: 0.095 in train. Your numbers will match only with the same `--limit`.

`/tmp/oem_try/split.json` lists the same 11 `val_regions` as the full dataset (`baybay`, `bielefeld`, ...): the
regions are chosen **before** `--limit` cuts the list. Run it a second time with the same `--out`:

```
/tmp/oem_try is not empty: remove it or choose another --out
```

That is the guard against mixing two runs (lines 144-145).

**Check your understanding.** *A photo is 1,248 px after resampling. How many crops along that side, and where do they
start?*
Answer: 1248 // 416 = 3, leftover 0, so 3 crops at `[0, 416, 832]`.

---

## 3. Stage B: putting the data on ClearML (`src/data/upload.py`, `src/data/make_test_set.py`)

### What happens

On your Mac. `upload.py` sends the whole `data/oem_416` folder to the ClearML files server as a **Dataset**, freezes
it (`finalize`) and prints its id. From then on any machine fetches exactly those files by id.

A second Dataset, the **frozen test set**, is made by `src/data/make_test_set.py` from whole scenes that neither train
nor val contains (for example the 5 OEM regions that `prepare_oem` skipped, or your labelled Singapore crops). The
pipeline does not read it: that no scene of it is also in train/val is checked once, when you build it
(`make_test_set --against <train/val id>` refuses with exit code 2). This document does not go through
`make_test_set.py` line by line.

> **In layman's terms:** you put the photo album in a sealed, numbered envelope in a shared locker. Whoever trains
> the model asks for "envelope e748..." and gets the same photos, never a newer copy someone edited.

### The code

`src/data/upload.py:29-34`, run once per dataset version.

```python
dataset = Dataset.create(dataset_project=a.project, dataset_name=a.name,
                         parent_datasets=[a.parent] if a.parent else None)
dataset.add_files(path=str(root))
dataset.upload()
dataset.finalize()                          # read-only from now on; fetched by id
print(f"dataset id: {dataset.id}")
```

Later, on the agent, `resolve_root` turns the id back into a local folder (`src/data/tiles.py:46-49`):

```python
if ds_id := cfg.data.get("clearml_dataset_id"):
    return Path(ClearMLDataset.get(dataset_id=ds_id).get_local_copy())   # cached download
return Path(cfg.data.root)                                                # ./data/oem_416 (local runs)
```

**Run it** (repo root, `PYTHONPATH=. python`):

```python
from clearml import Dataset
ds = Dataset.get(dataset_id="e74887ff0d2e48879d8fb83a935f51c5")
files = ds.list_files()                       # metadata only: nothing is downloaded
print(ds.name, len(files), [f for f in files if "aachen_10_0_417" in f])
```

Output *(run here)*:

```
oem-416 18263 ['train/images/aachen_10_0_417.png', 'train/masks/aachen_10_0_417.png']
```

18,263 = (7,867 train + 1,264 val) x 2 (image and mask) + `split.json`. Our crop is in the envelope, as an image and a mask.

**Is it fixed?** The id is **from you**: passed as `--param data.clearml_dataset_id=<id>` when launching (Stage D).
Without an id the training falls back to `data.root` (`conf/data/_oem_base.yaml:5`) and prints a
`[reproducibility] WARNING` (`src/training/train.py:82-87`), because a clone on another machine would read a
different folder.

**Why a Dataset and not "the agent downloads the zip from the internet"?** A finalized Dataset cannot change, so
"which data trained this model" has one answer: the id. A URL can serve different files tomorrow.

**Check your understanding.** *You fix a few wrong masks and run `upload.py` again with the same `--name`. What
happens to old runs?*
Answer: nothing. You get a **new** id. Old runs still point at the old id. New runs use the new id only if you pass
it (use `--parent <old id>` to store only the difference).

---

## 4. Stage C: the config (Hydra, `conf/`)

### What happens

Hydra reads `conf/config.yaml`, follows its `defaults:` list into one file per group, applies `key=value` overrides,
and hands the result to the script as one object, `cfg`. This happens at the start of **every** script, on your Mac
and on the agent. The full walk-through is `CONFIG_TO_TRAIN.md`. Here is only what our road run gets.

For `data=oem_road loss=road` the composed config contains *(run here)*:

```yaml
model:
  _target_: segmentation_models_pytorch.create_model     # conf/architecture/unet.yaml
  arch: Unet
  decoder_channels: [256, 128, 64, 32, 16]
  encoder_name: resnet34                                  # conf/encoder/resnet34_imagenet.yaml
  encoder_weights: imagenet
  in_channels: ${data.in_channels}                        # -> 3
  classes: ${len:${data.classes}}                         # -> 1 (one entry: road)
loss: {bce_weight: 0.3, dice_weight: 0.7, pos_weight: 3.0}  # conf/loss/road.yaml over loss/default.yaml
data:
  classes: {road: [4]}                                    # conf/data/oem_road.yaml
  root: ./data/oem_416                                    # conf/data/_oem_base.yaml
  divide_by: 255.0                                        # same scaling as the server
clearml:
  task_name: Unet-resnet34                                # ${model.arch}-${model.encoder_name}
```

`${len:...}` is a custom resolver registered in `src/__init__.py:4`: the number of class entries, or 1 if none.

> **In layman's terms:** the config is a recipe card assembled from index cards: one card for the oven (model), one
> for the ingredients (data), one for the seasoning (loss). Say "use the road cards" and the whole recipe changes
> to match.

**Why `classes: {road: [4]}` and not "train on all 9 OEM classes and pick road later"?** Production serves one model
per class, each with its own threshold. A one-channel model can be retrained, swapped and thresholded alone.
`[4]` is a list so one class can cover several ids (vegetation used `[5, 7]` before you decided on trees only).

**Check your understanding.** *What would `model.classes` be for `data=oem`, which has four classes?*
Answer: 4. `${len:${data.classes}}` counts the entries of `data.classes`.

---

## 5. Stage D: launching the pipeline (`src/orchestration/pipeline.py`)

### What happens

On your Mac, once. `pipeline.py` reads `pipeline/pipeline_oem.yaml`, works out every step and its settings
(`plan()`, plain Python, no ClearML), then asks ClearML to create the pipeline (`build()`), each step being a
**clone** of a base Task with some **Overrides** written onto it. The agent then runs the steps in order.

```
plan(c, ["road"])  ──>  6 dicts  ──>  build(): PipelineController.add_step(...) x 6  ──>  pipe.start(queue="services")
                                         base_task_id = newest_base_task_id("chisel-segmentation", "Unet-resnet34")
```

> **In layman's terms:** you do not send the worker a fresh recipe each time. You point at a master recipe already on
> the noticeboard ("Unet-resnet34") and attach a sticky note: "this time: road data, road seasoning".

### The code

**Block 1: settings become sticky notes.** `src/orchestration/pipeline.py:53-64`.

```python
def overrides(*param_dicts) -> dict:
    return {f"Overrides/{k}": str(v).lower() if isinstance(v, bool) else str(v)
            for d in param_dicts for k, v in d.items() if v is not None}
```

**Block 2: the train step for each class.** `src/orchestration/pipeline.py:90-98`.

```python
trains = [step(f"train_{n}", "train", GATES,
               {**c.train_params, "data": c.classes[n].get("data", n), "architecture": c.classes[n].architecture,
                "encoder": c.classes[n].encoder, "loss": c.classes[n].get("loss")}) for n in names]
```

`c.classes.road` is the line in `pipeline/pipeline_oem.yaml:33`:
`road: {data: oem_road, architecture: unet, encoder: resnet34_imagenet, loss: road}`.

**Run it** (repo root, `PYTHONPATH=. python`):

```python
from src.orchestration.pipeline import overrides
print(overrides({"data": "oem_road", "preflight.enabled": False, "loss": None}))
```

Output *(run here)*:

```
{'Overrides/data': 'oem_road', 'Overrides/preflight.enabled': 'false'}
```

Two rules show here: a Python `False` becomes the text `'false'` (what Hydra expects), and a `None` value is left out entirely (no sticky note at all).

### What `train_road` gets *(run here, `--dry-run`)*

```
train_road   after domain_check, label_check, serve_gate_pre   base=Unet-resnet34  queue=kaggle
  {'Overrides/data.clearml_dataset_id': 'e74887ff0d2e48879d8fb83a935f51c5',
   'Overrides/preflight.enabled': 'false',        <- train_params: the gates already checked the data
   'Overrides/data': 'oem_road', 'Overrides/architecture': 'unet',
   'Overrides/encoder': 'resnet34_imagenet', 'Overrides/loss': 'road'}
```

### What is fixed and where

| Thing | Where |
|---|---|
| Which steps exist and their order (3 gates -> trains -> serve_gate_post) | **hardcoded** in `plan()` (`pipeline.py:101-112`) |
| Which base Task and queue per step | `pipeline/pipeline_oem.yaml:22-26` |
| Architecture / encoder / loss per class | `pipeline/pipeline_oem.yaml:31-35` |
| Dataset ids | **you**, `--param` on the command line |
| Which base Task copy is used | the **newest created**, non-archived one with that name (`pipeline.py:119-128`) |

**Why the newest by creation time and not ClearML's own lookup by name?** ClearML's lookup also returns archived
tasks and skips failed ones, so after you re-register it could pick an old base Task pinned to an old commit. Using
`last_update` failed too: stopping an old task bumps it (`pipeline.py:120-123`).

### Try it (1 minute, touches nothing)

```bash
python -m src.orchestration.pipeline --config pipeline/pipeline_oem.yaml --dry-run \
    --param data.clearml_dataset_id=X --classes road
```

Expect five step lines (3 gates, `train_road`, `serve_gate_post`) *(run here)*. Then drop `--dry-run` and the `--param`:
it stops with `data.clearml_dataset_id is not set` (`pipeline.py:228`), before anything is created in ClearML.

**Check your understanding.** *Why does `train_road` get `preflight.enabled: false`?*
Answer: `domain_check` and `label_check` already ran the same checks once for all classes. Repeating them inside every
train step would waste GPU time (`pipeline/pipeline_oem.yaml:42`).

---

## 6. Stage E: on the agent, Overrides become the config (`src/common/clearml_utils.py`)

### What happens

On the Kaggle agent, at the very start of every step. The agent runs the base Task's command
(`python -m src.training.train`, **no arguments**). Hydra composes the defaults (`data: loveda`, `loss: default`...).
Then `init_clearml` asks ClearML for the clone's Overrides and **recomposes** the config with the values that differ.

```
Hydra defaults           Overrides on the clone         changed?          recomposed cfg
data=loveda          vs  data=oem_road                  yes  ──┐
loss=default         vs  loss=road                      yes  ──┼──> hydra.compose(overrides=[data=oem_road, loss=road,
architecture=unet    vs  architecture=unet              no     │        data.clearml_dataset_id=e748..., ...])
loss.bce_weight=0.5  vs  loss.bce_weight=0.5 (inherited) no  ──┘    -> loss.bce_weight = 0.3 from road.yaml
```

> **In layman's terms:** the worker reads the master recipe, then the sticky note. They only change the lines the
> note actually changes, so "use the road seasoning card" is not undone by an old line that still says "salt 0.5".

### The code

`src/common/clearml_utils.py:177-202`, inside `init_clearml`, right after `Task.init`.

```python
state = {k: _fmt(choices[k] if k in choices else OmegaConf.select(cfg, k)) for k in c.tunable
         if k in choices or not OmegaConf.is_config(OmegaConf.select(cfg, k))}
original = dict(state)
tunables = {k: _fmt(v) for k, v in task.connect(state, name="Overrides").items()}
if changed := {k: v for k, v in tunables.items() if v != original.get(k)}:
    cfg = recompose(hc, changed)
```

`task.connect(...)`: on your Mac it **records** the values. On the agent it **returns** the clone's values.
`recompose` (lines 139-143) re-runs `hydra.compose` with the changed keys as `key=value` overrides.

### Worked example: which keys are applied

Base Task registered with defaults. Clone edited by the pipeline. The rule: apply only a key whose clone value
differs from the base value.

| Key | Base Task value | Clone value | Applied? | Final value |
|---|---|---|---|---|
| `data` | `loveda` | `oem_road` | **yes** | `oem_road` |
| `loss` | `default` | `road` | **yes** | road.yaml: bce 0.3, dice 0.7 |
| `loss.bce_weight` | `0.5` | `0.5` (inherited, nobody edited it) | no | **0.3** (from road.yaml) |
| `preflight.enabled` | `true` | `false` | **yes** | `false` |
| `train.epochs` | `30` | `30` | no | 30 |

The trap in row 3: had every key been re-applied, `loss.bce_weight=0.5` would override `road.yaml`'s 0.3 and the
road run would silently use the default loss (`clearml_utils.py:25-27`, `142-143`).

**Is it fixed?** Only keys in `clearml.tunable` (`conf/config.yaml:95-129`) can be changed this way. Anything else
(for example `sweep.metric`) stays at its YAML value on the agent.

**Where to see what really ran:** Hyperparameters -> **Resolved** (written at lines 151-152). The Overrides section
shows inherited values that were not applied (`EXPERIMENT_TRACKING.md`).

**Check your understanding.** *On a clone you set `Overrides/loss.bce_weight` to `0.4`. What weight trains?*
Answer: 0.4. It differs from the base's 0.5, so it is applied **after** `loss=road`, and the later override wins.

---

## 7. Stage F: the gates (`src/gates/`)

### What happens

Three steps run **in parallel** on the agent before any training. Each is its own ClearML Task. Each ends with exit
code 2 when its check fails in `gate` mode (`fail_gate`, `src/common/clearml_utils.py:110-115`). ClearML marks the
step failed and **never creates** its children, so no GPU time is spent on a run that should not happen.

| Step | Question | Script | Default mode |
|---|---|---|---|
| `domain_check` | Do production images look like the training images? | `domain_check.py` -> `production_shift.py` | gate (`max_shift 0.5`) |
| `label_check` | Are labels balanced between train and val? Is the class too rare? | `label_check.py` -> `preflight.py` | diagnostic |
| `serve_gate_pre` | Can all chosen architectures run together inside the server's limits? | `serve_gate.py` -> `serve_check.py` | gate |

> **In layman's terms:** before the expensive cooking starts, three inspectors check: are the ingredients like what
> the customers eat, are the portions sensible, and will the dishes fit in the shop's oven?

The maths of domain shift, label balance and rarity is worked by hand in `GATES_EXPLAINED.md`. Here is the leak
check, because our crop's file name decides it. It is **not a pipeline step**: it runs once, when you build the frozen
test set (`make_test_set --against <train/val id>`, exit code 2 when a scene is shared).

### The test-set leak check, worked by hand

**Block 1: what a scene is.** `src/data/scenes.py:18-20`.

```python
def scene_of(name: str) -> str:
    return Path(name).stem.rsplit("_", 2)[0]      # aachen_10_0_417.png -> aachen_10
```

**Block 2: the decision.** `src/data/scenes.py:33-39`. No threshold: one shared scene is a leak.

```python
tv, te = scenes_of(train_val_paths), scenes_of(test_paths)
shared = sorted(tv & te)
return {..., "shared_scenes": len(shared), "leaked": len(shared) >= 1}
```

Steps: (1) strip the last two `_` parts of every image name, (2) make one set of scenes per side, (3) intersect.

| Case | Train/val images | Test images | Shared | Result *(run here)* |
|---|---|---|---|---|
| Pass | `aachen_10_0_0.png` | `aachen_1_0_0.png` | none (`aachen_10` is not `aachen_1`) | `leaked: False` |
| Fail | `aachen_10_0_0.png`, `vienna_3_0_0.png` | `aachen_10_0_0.png` | `aachen_10` | `leaked: True` (`make_test_set` exits 2) |
| Edge: underscore in the region | `al_qurnah_5_0_0.png` | — | scene `al_qurnah_5` | `rsplit(..., 2)` keeps `al_qurnah` whole |
| Edge: exactly 1 shared scene | — | — | 1 | fails (`>= 1`): there is no "small" leak |

**Run it** (repo root, `PYTHONPATH=. python`):

```python
from src.data.scenes import scene_of, find_leaks
print(scene_of("aachen_10_0_417.png"), scene_of("al_qurnah_5_0_0.png"))
print(find_leaks(["train/images/aachen_10_0_0.png"], ["images/aachen_1_0_0.png"]))
print(find_leaks(["train/images/aachen_10_0_0.png", "val/images/vienna_3_0_0.png"], ["images/aachen_10_0_0.png"]))
```

Output *(run here)*:

```
aachen_10 al_qurnah_5
{'train_val_scenes': 1, 'test_scenes': 1, 'shared_scenes': 0, 'shared': [], 'leaked': False}
{'train_val_scenes': 2, 'test_scenes': 1, 'shared_scenes': 1, 'shared': ['aachen_10'], 'leaked': True}
```

**Why scenes and not file names?** `aachen_10_0_0.png` and `aachen_10_0_417.png` are different files of the same
photo, side by side. A model that trained on one has seen half of the other's streets. Comparing names would call
that "no leak".

**Why it reads only file lists:** `dataset_files` uses `Dataset.get(...).list_files()` (`scenes.py:42-46`), the
Dataset's metadata. Nothing is downloaded, so this check takes seconds.

**Check your understanding.** *`label_check` reports a Wasserstein distance above its limit. Does the pipeline stop?*
Answer: not by default. `label_balance.mode` is `diagnostic` (`conf/preflight/default.yaml:23`): it is logged and
printed, and only `gate` mode adds to the failures that stop the run (`preflight.py:119-120`).

---

## 8. Stage G: training (`src/training/train.py`, `tiles.py`, `module.py`)

### What happens

On the Kaggle GPU, in the `train_road` step. The order inside `main()` (`src/training/train.py:289-347`):

```
1 init_clearml                (Stage E)                          train.py:294
2 resolve_root -> data folder (download Dataset e748..., cached) train.py:300
3 fingerprint the data, write run_config, upload them             train.py:302-307
4 DataLoaders: train (augmented, shuffled), val                   train.py:167-175
5 SegModule(cfg) -> build_model -> Unet/resnet34                  train.py:315
6 trainer.fit: epochs of train steps + a validation pass          train.py:327
7 reload best.ckpt (highest val/iou)                              train.py:329
8 sweep -> export -> metadata -> artifacts                         train.py:332-347   (Stages H-I)
```

### Our crop becomes a training sample

**Block 1: image and mask.** `src/data/tiles.py:132-147`, called by the DataLoader for every sample.

```python
def image(self, i):
    x = _read(self.imgs[i], self.c.in_channels).astype(np.float32) / float(self.c.divide_by)   # uint8 -> 0..1
    ...
def mask(self, i):
    m = _read(self.mask_dir / self.imgs[i].name)[0]                                            # OEM ids
    return np.stack([np.isin(m, list(ids)) for ids in self.c.classes.values()]).astype(np.float32)
```

For `aachen_10_0_417.png` *(run here)*:

| | Shape | Values |
|---|---|---|
| `x` (image) | `(3, 416, 416)` float32 | 0.078 .. 0.945 (= 20/255 .. 241/255) |
| `y` (mask) | `(1, 416, 416)` float32 | 1.0 where the id is `4`: **5,568** pixels (3.2 %), 0.0 elsewhere |

Ids `2 3 5 7 8` (rangeland, developed, tree, agriculture, building) all become 0: for this model they are "not
road".

**Run it** (repo root, `PYTHONPATH=. python`):

```python
import os
from pathlib import Path
from hydra import compose, initialize_config_dir
from src.data.tiles import TileDataset
with initialize_config_dir(config_dir=os.path.abspath("conf"), version_base="1.3"):
    cfg = compose("config", overrides=["data=oem_road", "loss=road", "clearml.enabled=false"])
ds = TileDataset(Path("data/oem_416"), "train", cfg)
x, y = ds[[p.name for p in ds.imgs].index("aachen_10_0_417.png")]
print(len(ds), tuple(x.shape), round(float(x.min()), 3), round(float(x.max()), 3), tuple(y.shape), int(y.sum()), round(float(y.mean()), 4))
```

Output *(run here)*:

```
7867 (3, 416, 416) 0.078 0.945 (1, 416, 416) 5568 0.0322
```

Read left to right: 7,867 train crops; the image tensor and its range; the mask tensor; 5,568 road pixels; 3.22 %. No `augment=True` here, so the crop is not flipped.

**Block 2: augmentation (train split only).** `src/data/tiles.py:71-86`. The same random flip / rotation for the
image and the mask, so the road stays under the road pixels.

```python
if torch.rand(1) < a.hflip:  x, y = x.flip(-1), y.flip(-1)          # conf augment.hflip 0.5
if torch.rand(1) < a.vflip:  x, y = x.flip(-2), y.flip(-2)          # conf augment.vflip 0.5
if a.rot90: k = int(torch.randint(0, 4, (1,))); x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
```

**Block 3: the network.** `src/model_factory.py:14`, called once by `SegModule.__init__` (`module.py:77`).

```python
model = instantiate(cfg.model, _convert_="all")   # = smp.create_model(arch="Unet", encoder_name="resnet34", classes=1, ...)
```

`_target_` (in `conf/architecture/unet.yaml`) is the function Hydra calls. The other keys of `cfg.model` are its
arguments. For our crop *(run here)*: input `(1, 3, 416, 416)` -> output **logits** `(1, 1, 416, 416)`: one raw score
per pixel (any real number: positive means "probably road"). 24,436,369 parameters.

**Run it** (repo root, `PYTHONPATH=. python`):

```python
# continues from the block above (cfg, x)
import torch
from src.model_factory import build_model
cfg.model.encoder_weights = None                 # random weights: no download, same shapes
model = build_model(cfg).eval()
with torch.no_grad():
    logits = model(x[None])                      # x[None]: add the batch axis -> (1, 3, 416, 416)
print(tuple(logits.shape), sum(p.numel() for p in model.parameters()))
```

Output *(run here)*:

```
(1, 1, 416, 416) 24436369
```

**Block 4: the loss.** `src/training/module.py:88-98`, every training and validation batch.

```python
bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)   # pos_weight 3.0: a missed road pixel costs 3x
return c.bce_weight * bce + c.dice_weight * self.dice(logits, y)              # 0.3 * BCE + 0.7 * Dice
```

- **BCE** (binary cross-entropy): judges every pixel on its own. With 3 % road, "everything is background" already
  scores well, so `pos_weight 3.0` makes each road pixel count three times.
- **Dice loss**: 1 minus the overlap between prediction and truth. It only cares about the road shape, however small,
  so it does not reward "all background". That is why road gets 0.7 Dice (`conf/loss/road.yaml`).

**Block 5: the score that picks the checkpoint.** `src/training/module.py:37-46` and `98-118`. At the end of each
epoch: threshold 0.5, count tp/fp/fn over **all** val pixels, then IoU.

```python
tp, fp, fn = pred * y, pred * (1 - y), (1 - pred) * y        # per pixel
return tp / (tp + fp + fn + 1e-8), ...                         # IoU
```

### Worked example: IoU on our crop (made-up predictions)

Truth: 5,568 road pixels. IoU = tp / (tp + fp + fn).

| Case | Model marks | tp | fp | fn | IoU |
|---|---|---|---|---|---|
| Good | 5,000 px, 4,500 of them road | 4,500 | 500 | 1,068 | 4500 / 6068 = **0.742** |
| Too careful | 2,000 px, all road | 2,000 | 0 | 3,568 | 2000 / 5568 = **0.359** |
| Too eager | everything (173,056 px) | 5,568 | 167,488 | 0 | 5568 / 173056 = **0.032** |
| Edge: all background | nothing | 0 | 0 | 5,568 | **0.0**, though 96.8 % of pixels are "correct" |

The last row is why **accuracy** (share of correct pixels) is not used: it would give 0.968 to a model that finds
no road at all.

**Run it** (repo root, `PYTHONPATH=. python`):

```python
# continues from the blocks above (y): the three extreme cases on the REAL mask of our crop
import torch
from src.training.module import confusion, iou_f1
yy = y[None]
def case(pred):
    c = confusion(pred, yy, (0, 2, 3)); iou, _ = iou_f1(c)
    tp, fp, fn = c[0].tolist(); return int(tp), int(fp), int(fn), round(iou.item(), 3)
print("everything:", case(torch.ones_like(yy)))
print("nothing:   ", case(torch.zeros_like(yy)))
print("truth:     ", case(yy.clone()))
```

Output *(run here)*:

```
everything: (5568, 167488, 0, 0.032)
nothing:    (0, 0, 5568, 0.0)
truth:      (5568, 0, 0, 1.0)
```

Printed as (tp, fp, fn, IoU). The first two match the "too eager" and "all background" rows of the table.

### What is fixed and where

| Thing | Value | Where |
|---|---|---|
| Epochs / batch / patience | 30 / 8 / 8 | `conf/config.yaml:20-24` (tunable) |
| Steps per epoch | 7,867 // 8 = **983** (`drop_last=True`) | from the data + batch size (`train.py:171`) |
| Optimizer | AdamW, lr 3e-4, weight decay 1e-4 | `conf/config.yaml:50-54` |
| LR schedule | cosine over `train.epochs` | **hardcoded** `module.py:179` |
| Val threshold during training | 0.5 | **hardcoded** `module.py:142` (the real threshold comes in Stage H) |
| Checkpoint rule | best `val/iou`, 1 kept | **hardcoded** `train.py:183` |
| Mixed precision | on CUDA only | `train.amp` + `train.py:182` |

*(Earlier run)* the first OEM road run (task `79c4c7c5`, 30 epochs on Kaggle, about 1 h 50 min) reached best val
IoU **0.615**.

**Check your understanding.** *Why is the val IoU computed from counts summed over all tiles rather than averaging one
IoU per tile?*
Answer: many val tiles have no road. Their per-tile IoU is 0/0, which is undefined (or 0 or 1 depending on a
convention), and would swamp the average. Summing tp/fp/fn first (`module.py:142`) weights every road pixel the
same.

---

## 9. Stage H: choosing the threshold (`src/training/sweep.py`, `export_onnx.py`)

### What happens

On the agent, right after training, with `best.ckpt` loaded. The model outputs a probability per pixel. The server
needs one cut-off: above it means road. The sweep tries every **threshold** (0.30, 0.35 ... 0.90 = 13 values) times
every **test-time augmentation (TTA)** set (`none`, `flip` = 4 views, `d4` = 8 views): **39 rows** of IoU, precision,
recall and F1 on the val split.

- **TTA**: run the model on flipped / rotated copies of the tile, undo the flip on each output, and average. It is
  often more accurate, but the **server does no TTA**.

**Block 1: the grid.** `src/training/sweep.py:41` and `39-40`.

```python
thr = torch.as_tensor(np.arange(s.thresholds.start, s.thresholds.stop + 1e-9, s.thresholds.step))   # 0.30..0.90
probs = torch.stack([_inv(module(_fwd(x, k, f)).sigmoid(), k, f) for k, f in TTA_SETS[tta]]).mean(0)
counts += confusion((probs[None] > thr.view(-1, 1, 1, 1, 1)).float(), y, (1, 3, 4))
```

**Block 2: the threshold that ships.** `src/export_onnx.py:68-75`, called from `train.py:247`.

```python
rows = [r for r in rows if r["tta"] == "none"]                 # the server runs no TTA
key = f"{metric}_{class_name}" if f"{metric}_{class_name}" in rows[0] else metric
return float(max(rows, key=lambda r: r[key])["threshold"])
```

### Worked example (made-up rows, run through `threshold_from_rows` *(run here)*)

| tta | threshold | IoU |
|---|---|---|
| none | 0.50 | 0.60 |
| none | 0.55 | **0.62** |
| none | 0.60 | **0.62** |
| none | 0.65 | 0.61 |
| d4 | 0.55 | 0.64 (best overall) |

Result: **0.55**.

**Run it** (repo root, `PYTHONPATH=. python`):

```python
from src.export_onnx import threshold_from_rows
rows = [{"tta": "none", "threshold": t, "iou": i} for t, i in [(0.50, 0.60), (0.55, 0.62), (0.60, 0.62), (0.65, 0.61)]]
rows.append({"tta": "d4", "threshold": 0.55, "iou": 0.64})
print(threshold_from_rows(rows, "iou", "road"))

import numpy as np                                # the real grid of conf sweep.thresholds
grid = np.arange(0.30, 0.90 + 1e-9, 0.05)
print(grid.round(2).tolist(), len(grid) * 3)      # x 3 TTA sets = rows in the sweep table
```

Output *(run here)*:

```
0.55
[0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9] 39
```

| Question | Answer | Why |
|---|---|---|
| Why not the d4 row (0.64)? | ignored | the server cannot reproduce d4: that IoU would never happen in production |
| 0.55 and 0.60 tie: which wins? | **0.55** | Python's `max` returns the first maximum; rows are in rising threshold order |
| What if the best is the top value, 0.90? | 0.90 ships, but it is a warning sign | the real best might be higher. The range was widened from 0.70 to 0.90 for exactly this reason (`conf/config.yaml:60`) |

The overall best row (here d4) is still logged as `sweep_best_*` for comparison, but only the `none` row's threshold
goes into the info file.

**Why sweep and not just use 0.5?** A rare, thin class usually wants a threshold away from 0.5, and the loss weights
(`pos_weight 3.0`) push probabilities up. *(Earlier run)* the road info file of the first OEM run had threshold 0.60.

> **In layman's terms:** the model says "73 % sure this is road". The sweep decides how sure is sure enough, by
> trying every cut-off on the exam and keeping the one that scored best *the way the shop will actually use it*.

**Check your understanding.** *Raising the threshold from 0.55 to 0.75: which of precision and recall goes up?*
Answer: precision. Fewer pixels pass, so fewer false alarms (precision up) but more missed road (recall down). ClearML
plots exactly this trade-off as `sweep/precision_recall (<tta>)` (`sweep.py:77-80`).

---

## 10. Stage I: export, shrink and server-path check (`src/export_onnx.py`, `src/shrink.py`)

### What happens

Still on the agent, in `export_for_server` (`src/training/train.py:234-281`):

```
best model (PyTorch, logits)
  └─ export_model: Sequential(model, Sigmoid) -> torch.onnx.export at 1 x 3 x 1280 x 1280 -> onnx/road.onnx (~98 MB)
       └─ parity check: onnxruntime vs PyTorch on one random input, max |diff| <= 1e-3
       └─ info file onnx/road.onnx.json: classes, threshold 0.55, input/output contract
  └─ shrink_and_record: int8 weights -> onnx/shrunk/road.onnx (~25 MB), sha256 + task id + commit into the info file
  └─ validate_onnx: IoU of BOTH files on 32 val tiles, through the server's pre/post-processing
  └─ upload artifacts: onnx, onnx_shrunk, onnx_meta
```

- **ONNX**: a file format for a trained network that does not need PyTorch to run. The server uses `onnxruntime`.
- **Info file**: the small `.onnx.json` next to the model. The server reads the threshold from it.

> **In layman's terms:** the recipe is rewritten in the shop's own language (ONNX), proof-read against the original
> (parity check), compressed to a quarter of its size (shrink), and then cooked once in a copy of the shop's oven to
> make sure it still tastes right (server-path check).

### Block 1: the export contract

`src/export_onnx.py:95-115`.

```python
model = torch.nn.Sequential(network.cpu().eval(), torch.nn.Sigmoid()).eval()   # logits -> probabilities 0..1
torch.onnx.export(model, dummy, str(out), input_names=["images"], output_names=["probs"], opset_version=opset, dynamo=False)
...
if diff > 1e-3:
    raise RuntimeError(f"ONNX parity failed: {diff}")
```

**Why a fixed 1280 x 1280 and not the 416 it was trained on?** The server always feeds 1280 x 1280 tensors
(`INPUT_SIZE`, Stage L). A convolutional network like this Unet applies the same small filters everywhere, so a model
trained on 416 crops runs on 1280 tiles. What matters is that the **pixel size** (0.6 m) is the same, not the tile size.

### Block 2: the int8 shrink, worked by hand

`src/shrink.py:84-111` (copied from `chisel-pipeline-convert`, kept byte-identical). Every weight tensor with at least
16,384 values (`DEFAULT_MIN_ELEMENTS`, line 26) is stored as int8 plus a scale and offset. In the graph,
`Cast -> Mul -> Add` turns it back into float32 when the model runs.

```python
zero_point = round(-min_val * inverse_range * 255.0) - 128
quantized_values = np.clip(np.round(float_values * inverse_range * 255.0) + zero_point, -128, 127).astype(np.int8)
scale_value = range_val / 255.0                       # restored value = q * scale + (-zero_point * scale)
```

Steps: range = max - min; scale = range / 255; zero point shifts the minimum onto -128; round; clip to -128..127;
restore.

| Case | Weights | zero point | int8 | Restored *(run here)* | Largest error |
|---|---|---|---|---|---|
| Symmetric | -0.5, 0, 0.25, 0.5 | 0 | -128, 0, 64, 127 | -0.502, 0, 0.251, 0.498 | 0.002 |
| Lopsided | -0.2, -0.1, 0, 0.6 | -64 | -128, -96, -64, 127 | -0.2008, -0.1004, 0, 0.5992 | 0.0008 |
| Edge: hits the clip | 0.5 above (127.5 rounds to 128) | 0 | 127, not 128 | 0.498 | one step (scale = 0.0039) |

Each weight moves by at most about one step (range / 255). Over millions of weights the errors mostly cancel, which
is why the server-path check below compares the two files. *(Earlier run)* the production road file:
97,739,513 bytes -> 24,623,542 bytes, server-path IoU 0.458 full vs 0.460 shrunk (drop -0.0015) on 32 tiles: the
shrink cost nothing measurable.

**Run it** (repo root, `PYTHONPATH=. python`):

```python
import numpy as np
def int8_roundtrip(v):                            # the arithmetic of quantize_tensor, without the ONNX graph
    v = np.asarray(v, np.float32)
    lo, hi = v.min(), v.max(); rng = hi - lo
    zp = round(-lo / rng * 255.0) - 128
    q = np.clip(np.round(v / rng * 255.0) + zp, -128, 127).astype(np.int8)
    s = rng / 255.0
    return zp, q.tolist(), [round(float(t), 4) for t in q * s - zp * s]
print(int8_roundtrip([-0.5, 0, 0.25, 0.5]))
print(int8_roundtrip([-0.2, -0.1, 0.0, 0.6]))
```

Output *(run here)*:

```
(0, [-128, 0, 64, 127], [-0.502, 0.0, 0.251, 0.498])
(-64, [-128, -96, -64, 127], [-0.2008, -0.1004, 0.0, 0.5992])
```

Printed as (zero point, int8 values, restored floats): the two rows of the table above.

### Block 3: scoring at the scale the server really uses

`src/export_onnx.py:162-168` and `153-161`.

```python
def to_native_tile(img, size):                       # a piece of a LARGE production image
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[:min(h, size), :min(w, size)] = img[:size, :size]      # 416 crop in the top-left corner, rest 0
```

The server treats an image in two ways (Stage L):

| Production image | Server does | Our 416 crop under that rule | Config |
|---|---|---|---|
| > 1280 px (97 % of Chisel crops) | cut into 1280 tiles, **no resize** | `native`: crop at its own scale, padded with 0 | `export.onnx.validate.scale: native` (default) |
| <= 1280 px | **letterbox**: resized up to 1280 | 416 -> 1280 = **3.08x** bigger (r = 1280 / 416) | `scale: letterbox` |

*(Earlier run)* the same road ONNX scored **0.344** with letterbox and **0.625** at native scale on 24 val crops. The
letterbox number measures roads three times wider than any the model trained on. That is why `native` is now the
default.

**Run it** (repo root, `PYTHONPATH=. python`):

```python
import numpy as np
from src.export_onnx import letterbox, to_native_tile
for h, w in ((416, 416), (900, 1200)):
    padded, r, pad = letterbox(np.zeros((h, w, 3), np.uint8), 1280)
    print((h, w), "->", padded.shape, round(r, 3), pad)
tile = to_native_tile(np.full((416, 416, 3), 200, np.uint8), 1280)
print(tile.shape, tile[[0, 415, 416], [0, 415, 416], 0])   # inside, last pixel, first padded pixel
```

Output *(run here)*:

```
(416, 416) -> (1280, 1280, 3) 3.077 (0.0, 0.0)
(900, 1200) -> (1280, 1280, 3) 1.067 (0.0, 160.0)
(1280, 1280, 3) [200 200   0]
```

Letterbox: the 416 crop is scaled 3.077x and fills the whole tile (no padding); the 900 x 1200 image is scaled 1.067x with 160 px bands top and bottom. Native: the crop keeps its pixels (200) up to 415, and 0 starts at 416.

**Check your understanding.** *The parity check passes with max |diff| = 2e-4. Does that prove the shrunk file is fine?*
Answer: no. Parity is checked on the full `road.onnx` only (`export_model`). The shrunk file is judged by the
server-path IoU and `onnx_shrunk_iou_drop` (`train.py:272-273`).

---

## 11. Stage J: what the train Task leaves behind, and the last gate

### Artifacts of `train_road`

| Artifact | What it is | Used by |
|---|---|---|
| `resolved_config`, `hydra_snapshot`, `run_config` | the exact config, and how to re-run it anywhere | you, reproducing |
| `onnx` | the full-precision `road.onnx` | reference |
| **`onnx_shrunk`** | `shrunk/road.onnx`: **the production file** | serve_gate_post, the Chisel server |
| **`onnx_meta`** | `road.onnx.json`: threshold, sha256 of both files, task id, commit, server-path IoU | the Chisel server |
| `best_checkpoint` | `best.ckpt` (PyTorch) | resume, re-export, `init_from` |
| `metadata` | `metadata.json`: config, sweep table, preflight, data hashes | audits |

Then `serve_gate_post` (`src/gates/serve_gate.py:45-65`) finds its sibling `train_<class>` Tasks by the pipeline's
`pipe: <id>` tag, downloads their `onnx_shrunk` + `onnx_meta`, and measures **all of them together** through the
server's code path inside the production pod's memory (request 16 GiB minus a 2 GiB margin = 14 GiB, `conf/serve/default.yaml`). It
runs in a fresh process (`serve_runner.run`, inside Docker when it answers) so that the download does not count towards peak memory.

**Why test after training when `serve_gate_pre` already passed?** The pre gate used **untrained** models of the same
architectures: same size, same speed. It catches "can never fit" before the GPU hours. The post gate checks the real
files, so it also catches a mistake such as a wrong architecture in the pipeline YAML.

---

## 12. Stage K: deploying to the Chisel server

### What happens

By hand, today: download the two artifacts and put them in the server's `models/` folder **under the class name**.

```
train_road artifacts                   Chisel/models/
  onnx_shrunk  (shrunk/road.onnx)  ->  road.onnx
  onnx_meta    (road.onnx.json)    ->  road.onnx.json        <- the server reads "threshold" from here
```

The server repo here is `~/Desktop/chisel - sitmulate /lectern-models/Chisel` (note the space before the last `/`),
branch `feature/semantic-models`.

### A snippet to do it (not in the repo; run from the Chisel folder)

```python
from clearml import Task
import hashlib, json, shutil

t = Task.get_task(task_id="<train_road task id>")
shutil.copy(t.artifacts["onnx_shrunk"].get_local_copy(), "models/road.onnx")
shutil.copy(t.artifacts["onnx_meta"].get_local_copy(), "models/road.onnx.json")
want = json.load(open("models/road.onnx.json"))["files"]["onnx_shrunk"]["sha256"]
got = hashlib.sha256(open("models/road.onnx", "rb").read()).hexdigest()
print("sha256 OK" if got == want else f"MISMATCH: {got} != {want}")
```

Expect `sha256 OK`. A mismatch means you copied the full `onnx` instead of `onnx_shrunk`: the info file lists both
hashes (`files.onnx` and `files.onnx_shrunk`), and production must match `onnx_shrunk`.

**Why the sha256 check?** The info file is written on the agent from the file it produced. Matching hashes prove that
the file on the server is that file, so a road mask in production can be traced back to the task, the commit and the
data (`source` block in the info file).

---

## 13. Stage L: one request through the server (`Chisel/server.py`, `libs/`)

### What happens

The web app sends a JSON request: a base64 PNG of the area the user drew (`map_segment_image`, transparent outside
the polygon) and its area in square metres (`total_area`). `server.py` runs every model on it and returns one
coloured mask and one area per class.

```
PNG (RGBA, e.g. 3000 x 2000)                                         server.py:282-437
  │ alpha > 0  -> visible_area                                       :296-300
  │ > 1280 px? -> slice_and_infer                                    :323-342
  │      pad with 0 to 3840 x 2560, cut 6 tiles of 1280              libs/slice_inference.py:42-82
  │      per tile: preprocess_image (letterbox to 1280: r = 1, no pad here) -> BGR->RGB, /255, (1,3,1280,1280)
  │      per tile x per model (4): ONNXModel.predict -> probs        server.py:142-160
  │      postprocess_semantic_masks(probs, threshold from road.onnx.json) -> 0/255 tile mask   :257-262
  │      stitch with np.maximum, crop back to 3000 x 2000            slice_inference.py:100-102, 168-169
  │ AND with visible_area (drop what is outside the polygon)         server.py:346-348
  │ MaskProcessor.generate_labeled_masks: one class per pixel, + "open"  libs/mask_processor.py:8-55
  │ colour, PNG, area = pixels x (total_area / visible pixels)       server.py:409-432
  ▼
[{"category": "road", "area": ..., "mask_image": <base64 PNG>}, ...]
```

> **In layman's terms:** the shop cuts the customer's big photo into oven-sized pieces, cooks every piece with each
> of the four recipes, glues the pieces back together, settles arguments where two recipes claim the same spot,
> paints each class its colour and tells the customer how many square metres each covers.

### Block 1: the threshold comes from the info file

`Chisel/server.py:93-100`, once per model at startup (`setup`).

```python
sidecar = model_path + ".json"                    # models/road.onnx.json
if os.path.exists(sidecar):
    with open(sidecar) as f:
        self.threshold = json.load(f).get("threshold")
    if self.threshold is None:
        raise ValueError(f"{sidecar} has no threshold")
```

and `server.py:258-262`, for every tile:

```python
if model.threshold is not None:        # semantic model: its own sidecar threshold, not the YOLO confidence
    mask = postprocess_semantic_masks(outputs, original_shape, ratio, pad, input_size=input_size, conf_threshold=model.threshold)
```

So `"confidence": 0.13` for road in `DEFAULT_MODEL_SETTINGS` (`server.py:45-50`) is **ignored** for a semantic model.
It was the old YOLO setting. Without an info file the server would take the YOLO path and fail on a semantic output.

### Block 2: probabilities to a 0/255 mask

`Chisel/libs/postprocess_semantic.py` (identical to `serving/postprocess_semantic.py` in this repo, checked).

```python
probs = outputs[0][0, 0]                                         # (1280, 1280)
tile = cv2.resize(probs[top:bottom, left:right], (original_shape[1], original_shape[0]), interpolation=cv2.INTER_LINEAR)
return (tile > conf_threshold).astype(np.uint8) * 255
```

### Worked example: slicing and areas

Steps (`slice_inference.py:42-72`): pad each side up to a multiple of 1280 with black, start a tile every 1280 px,
run every model on every tile.

| Request | Padded to | Tiles | Model runs (x 4 classes) | Path |
|---|---|---|---|---|
| 3000 x 2000 | 3840 x 2560 (pad 840 right, 560 bottom) *(run here)* | 3 x 2 = 6 | 24 | sliced, native scale |
| 1280 x 1280 | 1280 x 1280 | 1 | 4 | **not** sliced (needs > 1280): letterbox with r = 1, same pixels |
| 900 x 1200 | — | 1 | 4 | letterbox: r = 1.067, resized to 1280 x 960, 160 px grey (114) bands top and bottom *(run here)* |
| Edge: 416 x 416 | — | 1 | 4 | letterbox: **3.08x** enlarged: the weak case from Stage I |

Area: `area_per_pixel = total_area / visible pixels` (`server.py:317`). Made-up: the polygon covers 6,000,000
visible pixels and `total_area` = 2,160,000 m², so 0.36 m² per pixel (0.6 m x 0.6 m, consistent with Stage A). A
road mask of 300,000 pixels reports 300,000 x 0.36 = **108,000 m²**.

**Run it** (repo root, `PYTHONPATH=. python`):

```python
for H, W in ((2000, 3000), (1280, 1280)):          # (height, width), as numpy shapes are
    ph, pw = (-H) % 1280, (-W) % 1280               # slice_inference.py:43-44
    print((H, W), "pad", (ph, pw), "->", (H + ph, W + pw),
          "tiles", ((H + ph) // 1280) * ((W + pw) // 1280), "sliced", H > 1280 or W > 1280)
```

Output *(run here)*:

```
(2000, 3000) pad (560, 840) -> (2560, 3840) tiles 6 sliced True
(1280, 1280) pad (0, 0) -> (1280, 1280) tiles 1 sliced False
```

### Worked example: who wins a pixel claimed by two classes

`libs/mask_processor.py:36-40`. Categories are visited in `MODEL_SETTINGS` order: vegetation, building, water, road.
A class takes a pixel only if its value is **strictly greater** than the best so far.

| Pixel | vegetation | building | water | road | Winner |
|---|---|---|---|---|---|
| A | 0 | 0 | 0 | 255 | road |
| B | 255 | 0 | 0 | 255 | **vegetation** (road's 255 is not > 255) |
| C | 0 | 255 | 0 | 255 | **building** |
| D (visible) | 0 | 0 | 0 | 0 | `open` |

Masks are 0 or 255, so every tie goes to the class listed **first**. Road is listed last, so it loses every pixel
another class also claims (for example a road under tree canopy). Per-class IoU from the pipeline does not see this,
because each model is scored alone.

**Run it** (repo root, `PYTHONPATH=. python`):

```python
import sys
import numpy as np
sys.path.insert(0, "/Users/khoocheekuang/Desktop/chisel - sitmulate /lectern-models/Chisel")
from libs.mask_processor import MaskProcessor
px = lambda *v: np.array([v], np.uint8)            # 4 pixels in a row: A, B, C, D
masks = {"vegetation": px(0, 255, 0, 0), "building": px(0, 0, 255, 0), "water": px(0, 0, 0, 0),
         "road": px(255, 255, 255, 0)}             # same order as MODEL_SETTINGS
out = MaskProcessor.generate_labeled_masks(masks, visible_area=px(255, 255, 255, 255))
print({k: v[0].tolist() for k, v in out.items()})
```

Output *(run here)*:

```
{'vegetation': [0, 255, 0, 0], 'building': [0, 0, 255, 0], 'water': [0, 0, 0, 0], 'road': [255, 0, 0, 0], 'open': [0, 0, 0, 255]}
```

Road claimed A, B and C but keeps only A: vegetation took B and building took C. D, claimed by nobody, became `open`. This is the server's own code, run on four pixels.

### What is fixed and where (server)

| Thing | Value | Where |
|---|---|---|
| Tile size, input size | 1280 / 1280 | env `SLICE_SIZE`, `INPUT_SIZE` (`server.py:63, 67`) |
| Threads | 2 workers, 2 onnxruntime threads per model | env `THREAD_POOL_SIZE` (`:61`); intra 2 **hardcoded** (`:118`) |
| Pixel limit | 40,000,000 visible px, else empty masks | env `PIXEL_SIZE_LIMIT` (`:64`, `:309-315`) |
| Threshold | info file `threshold` | **from the pipeline** (`onnx_meta`) |
| Class order (tie-break) | vegetation, building, water, road | env `MODEL_SETTINGS` or `DEFAULT_MODEL_SETTINGS` (`:26-51`) |
| Colours | road `[0, 234, 255, 102]` (BGRA) | env `COLOR_DICTIONARY` (`:75-76`) |

**Check your understanding.** *You retrain road and the new info file says threshold 0.45. What must you change in
`server.py`?*
Answer: nothing. Copy the new `road.onnx` and `road.onnx.json` and restart: the threshold is read from the info file at
startup (`server.py:93-100`).

---

## 14. The whole journey of `aachen_10_0_417.png`, in one table

| Stage | Our crop is now | Where |
|---|---|---|
| A | 416 x 416 PNG cut at (y 0, x 417) from the 833 px resample of a 1000 px, 0.5 m photo | `data/oem_416/train/images/` |
| B | one of 7,867 train files inside Dataset `e748...` | ClearML files server |
| C/E | selected by `data=oem_road`: its mask means "id 4 or not" | `cfg.data.classes` |
| G | `x` (3, 416, 416) in 0..1, `y` (1, 416, 416) with 5,568 ones; one of the 983 batches of 8 per epoch, flipped and rotated at random | GPU |
| G | its pixels pull the weights through 0.3 BCE (road x3) + 0.7 Dice | `best.ckpt` |
| H | not used: train crops do not vote on the threshold (val does) | — |
| I | not used either: the server-path check uses 32 **val** tiles | — |
| K/L | what it taught lives in `models/road.onnx` (24.6 MB int8) with `threshold` from the info file | Chisel server |

---

## 15. Summarise it yourself

Before reading on, write five lines from memory: (1) who runs the training, (2) how the agent knows to use road and
not LoveDA, (3) which number decides the production threshold and why TTA is excluded, (4) which file the server
loads and where its threshold comes from, (5) one way a correct road model can still lose pixels in production.

Answers to compare with: (1) the Kaggle agent, cloning the base Task `Unet-resnet34` at its commit. (2) the
pipeline writes `Overrides/data=oem_road` onto the clone, and `init_clearml` recomposes Hydra with every changed key.
(3) the best IoU among the sweep rows with `tta == "none"`, because the server runs no TTA. (4) `onnx_shrunk` saved as
`models/road.onnx`, threshold from `road.onnx.json`. (5) any of: a tie with vegetation/building/water (listed
first), a small image letterboxed 3x, a polygon over 40 M pixels (empty masks).

## 16. Break it on purpose (10 minutes)

1. `python -m src.training.train data=oem_raod clearml.enabled=false`. Output *(run here)*, the start of it:

   ```
   In 'config': Could not find 'data/oem_raod'

   Available options in 'data':
   	_loveda_base
   	_oem_base
   	building
   	...
   	oem_road
   	...
   ```

   Hydra looked for `conf/data/oem_raod.yaml` and lists every file in `conf/data/`. Nothing ran: the error comes
   before `main()`.
2. `python -m src.orchestration.pipeline --config pipeline/pipeline_oem.yaml --dry-run --classes roads`.
   Output *(run here)*:

   ```
   unknown classes ['roads']; pipeline.yaml has ['building', 'road', 'water', 'vegetation']
   ```

   From `pipeline.py:73-74`. Drop `--dry-run` instead and you get the other guard:

   ```
   data.clearml_dataset_id is not set: pass --param data.clearml_dataset_id=<id> (the id printed by python -m src.data.upload)
   ```

3. In a scratch copy of the Chisel `models/` folder, delete `"threshold"` from `road.onnx.json` and start the server.
   Expect `road.onnx.json has no threshold` at startup (`server.py:99-100`). Do this in a copy, never in the
   production folder. *(Not run here: it needs the server's own environment.)*
