# How config.yaml gets into train.py

# 0. The big picture first

**Running example for every section.** One value, `train.epochs`, followed from the YAML file to the line of code that uses it. It is `30` in `conf/config.yaml`; we change it to `5` on the command line, with `data=oem_road` (the OEM road model). Every terminal block below is real output from this repository (2026-11-23), not a mock-up.

```text
conf/config.yaml + conf/data/oem_road.yaml + ...      (YAML text files)
                │
                ▼  @hydra.main  (train.py:288)  reads the files + your command-line overrides
        cfg  ← ONE Python object holding the whole config
                │
                ▼  main(cfg)  (train.py:289), then 2 more layers on top (offline, ClearML)
                │
     ┌──────────┼──────────────┬──────────────────┐
     ▼          ▼              ▼                  ▼
 L.Trainer   TileDataset    SegModule          build_model
 cfg.train   cfg.data       cfg.loss           cfg.model
 .epochs     .root ...      cfg.optimizer      (_target_)
```

There is no code in `train.py` that opens or parses a YAML file. Hydra turns the files into one object, `cfg`, and hands it to `main()`. From then on, everything is plain attribute access: `cfg.train.epochs`.

**Words used below, one sentence each:**
- **Hydra:** the library that builds the config from many YAML files and your command line.
- **Config group:** a folder of interchangeable files where you pick one, e.g. `conf/data/` → `data=oem_road`.
- **Compose:** merge the picked files into one config.
- **Override:** a `key=value` on the command line that replaces a value from the files.
- **Decorator:** a line starting with `@` above a function; it wraps the function and runs first.
- **DictConfig:** OmegaConf's config object: a dictionary that also allows dot access (`cfg.train.epochs`).
- **Interpolation:** a value written `${other.key}`: "copy the value from there".
- **Resolver:** a small named function used inside `${...}`, e.g. `${len:...}`.
- **`_target_`:** a key that names a Python function; Hydra calls it with the rest of the block as arguments.

**In layman's terms:** Hydra is a waiter. You order from the menu (the `conf/` files, plus your changes on the command line); the waiter brings one tray (`cfg`); each cook (trainer, dataset, model) takes only the dish with their name on it.

Sources for the ideas: Hydra documentation (hydra.cc: *Your first Hydra app*, *Override grammar*, *Instantiating objects*), OmegaConf documentation (*Variable interpolation*, *Custom resolvers*, *Struct flag*). File names and line numbers come from this repository.

---

# 1. What is inside config.yaml

The file you download from a run (`.hydra/config.yaml`, or `run_config/config.yaml`) is the **composed** config: Hydra already merged the groups, so it has no `defaults:` list. The repo's `conf/config.yaml` is the starting point that still has one:

```yaml
# conf/config.yaml (top)
defaults:
  - architecture: unet          # → conf/architecture/unet.yaml
  - encoder: resnet34_imagenet  # → conf/encoder/resnet34_imagenet.yaml
  - loss: default               # → conf/loss/default.yaml
  - data: loveda                # → conf/data/loveda.yaml   (data=oem_road swaps this one)
  - preflight: default
  - serve: default
  - _self_
```

**In layman's terms:** `conf/` is a recipe book with chapters; the downloaded `config.yaml` is the single recipe card printed from it.

The sections, in the order `train.py` uses them:

| Section | What it decides | Read in |
|---|---|---|
| `seed` | the random seed (42) | train.py:296 |
| `data` | folder, splits, class ids, ÷255 | tiles.py:36, train.py:171–134 |
| `preflight` | data checks before training | train.py:309 |
| `train` | epochs, batch size, workers, patience, AMP | train.py:169, 138–143 |
| `model`, `pretrain` | which network, which starting weights | model_factory.py:14 |
| `loss` | BCE and Dice weights | module.py:91 |
| `optimizer` | AdamW, learning rate, weight decay | module.py:173–132 |
| `augment` | flips, rotations, production look | tiles.py:124 |
| `sweep`, `export` | after training: thresholds, ONNX | train.py:225, 173 |
| `clearml` | tracking, which keys are editable | clearml_utils.py (`init_clearml`) |
| `serve` | the serve gate, a **separate** pipeline step | not read by train.py |

`serve` is in the file only because every composed config carries every group.

---

# 2. Step 1: the decorator builds `cfg`

**File:** `src/training/train.py`, lines 288–289. **Runs:** first, before any of your code.

```python
@hydra.main(config_path="../../conf", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
```

What happens behind the call:
1. Hydra starts at `conf/config.yaml` (`config_path` + `config_name`).
2. It loads one file per group named in `defaults:`.
3. It applies your command-line overrides (`train.epochs=5`, `data=oem_road`).
4. It writes the result to `outputs/<date>/<time>/.hydra/config.yaml`.
5. Only then it calls `main(cfg)`.

**See it without training.** `--cfg job` prints the final `cfg` and stops; `--resolve` fills in the `${...}` values:

```bash
python -m src.training.train data=oem_road train.epochs=5 --cfg job --resolve
```

```text
model:
  arch: Unet
  encoder_name: resnet34
  classes: 1            ← computed: ${len:${data.classes}}, road only
data:
  root: ./data/oem_416  ← came from conf/data/oem_road.yaml
train:
  epochs: 5             ← your override beat the 30 in conf/config.yaml
```

**In layman's terms:** before the kitchen opens, the waiter has already written the full order on one ticket, including your "make it 5, not 30".

**Check your understanding.** *You run `python -m src.training.train` with no arguments. Which data does it train on?* **Answer:** LoveDA, because `conf/config.yaml` has `data: loveda` in its `defaults:` list.

---

# 3. Step 2: indentation becomes dots

| In the YAML | In Python | Value |
|---|---|---|
| `train:` → `  epochs: 5` | `cfg.train.epochs` | `5` |
| `data:` → `  classes:` → `    road: [4]` | `cfg.data.classes.road` | `[4]` |
| `optimizer:` → `  lr: 0.0003` | `cfg.optimizer.lr` | `0.0003` |

One level of indentation is one more dot.

**Check your understanding.** *How do you read the TTA list in Python?* **Answer:** `cfg.sweep.tta` → `['none', 'flip', 'd4']`.

---

# 4. Step 3: `cfg` is passed down; each part reads its own section

**The running example arrives.** `src/training/train.py`, line 186, inside `main`, after the DataLoaders are built:

```python
trainer = L.Trainer(max_epochs=cfg.train.epochs, ...)      # → max_epochs=5
```

`cfg` itself is handed to the other parts, and each reads only its section:

```python
# train.py:171   the dataset gets the whole cfg, reads cfg.data and cfg.augment
TileDataset(root, cfg.data.splits.train, cfg, augment=True)

# train.py:315   the Lightning module gets the whole cfg
module = SegModule(cfg)

# module.py:173  inside SegModule.configure_optimizers
o = self.cfg.optimizer          # o.name = "AdamW", o.lr = 0.0003, o.weight_decay = 0.0001
```

Two sections work differently from plain `cfg.x.y` reads.

**`model:` is one function call (`_target_`).** `src/model_factory.py`, line 14:

```python
model = instantiate(cfg.model, _convert_="all")
```

```yaml
model:
  _target_: segmentation_models_pytorch.create_model
  arch: Unet
  encoder_name: resnet34
  in_channels: ${data.in_channels}
  classes: ${len:${data.classes}}
```

becomes `smp.create_model(arch="Unet", encoder_name="resnet34", in_channels=3, classes=1, ...)`. No code reads `cfg.model.arch` to build the network; the whole block is the call.

**`${...}` values are filled in when read.** The `len` resolver is defined in `src/__init__.py`, line 4: `len(x) if x else 1`. Worked by hand:

| Case | `data.classes` | `len(...)` | `model.classes` |
|---|---|---|---|
| `data=oem_road` (our example) | road | 1 | **1** |
| `data=loveda` | building, road, water, vegetation | 4 | **4** |
| edge: `data=buildings` | `null` (masks already 0/1) | empty → falls back | **1** |

So `model.classes` follows the `data` group by itself; you never edit the `model` section to change classes.

**In layman's terms:** most cooks read one line off the ticket ("5 epochs"). The model cook is handed a whole pre-filled order form and just submits it.

**Check your understanding.** *You run with `optimizer.lr=0.001`. Which file and line uses the 0.001?* **Answer:** `src/training/module.py`, line 178, in `configure_optimizers`, as `o.lr`.

---

# 5. Step 4: `cfg` is finished in layers

**File:** `src/training/train.py`, lines 293–294, the first lines of `main`:

```python
cfg = offline.apply(cfg)          # layer 3: CHISEL_OFFLINE (local weights, ClearML off)
task, cfg = init_clearml(cfg)     # layer 4: ClearML "Overrides" edited on a cloned task
```

| Layer | Example | Wins over |
|---|---|---|
| 1. `conf/` files | `epochs: 30` | nothing |
| 2. command line | `train.epochs=5` | 1 |
| 3. offline mode | `pretrain.source=local` | 1–2 |
| 4. ClearML Overrides | `train.epochs=50` typed in the web UI | 1–3 |

**Why this matters:** Hydra writes `.hydra/config.yaml` after layer 2, before layers 3 and 4. For a cloned ClearML task whose Overrides you edited, that file is missing your edits. The `run_config` artifact is saved after all four layers, so it is the one to download.

**In layman's terms:** the ticket gets two more stamps after the waiter writes it: one from the offline kitchen, one from the manager (ClearML). The photocopy taken before the stamps is not the real order.

**Check your understanding.** *You clone a task, set `train.epochs=50` in Overrides, and it runs on Kaggle. What does its `.hydra/config.yaml` say?* **Answer:** `epochs: 30` (the base value), while the run really trained 50. `run_config/config.yaml` says 50.

---

# 6. A safety net, tested on purpose

A typo in an override is refused:

```text
$ python -m src.training.train train.epochz=5 --cfg job
Could not override 'train.epochz'.
To append to your config use +train.epochz=5
Key 'epochz' is not in struct
```

**Struct mode** (OmegaConf): the config refuses keys it does not already have, so typos fail loudly.

With `+` in front, Hydra adds the key (`epochz: 5` appears in the printed config), but no code reads `cfg.train.epochz`, so it does nothing and training still runs 30 epochs. Use `+` only for keys the code really reads.

---

# 7. What is set where

| Value | Kind | Where |
|---|---|---|
| `epochs: 30`, `lr: 0.0003`, `batch_size: 8` | default, overridable | `conf/config.yaml` |
| `arch: Unet`, road = id 4, `root: ./data/oem_416` | picked by group | `conf/architecture/`, `conf/data/` |
| `model.classes: 1`, `task_name: Unet-resnet34` | computed when read | `${...}` interpolations |
| the `len` resolver, `shuffle=True`, `drop_last=True` | hardcoded | `src/__init__.py:4`, `train.py:171` |
| tile count (7,867), data sha256 | from the data | measured at run time, not in the config |

---

# 8. Try it (under 1 minute, nothing trains)

```bash
.venv/bin/python -m src.training.train data=oem_water optimizer.lr=0.001 --cfg job --resolve \
  | grep -E "classes|lr:|root"
```

**Predict first, then run.** You should see `classes: 1`, `lr: 0.001`, `root: ./data/oem_416`, and water's id list (`6` in OEM).

**Break it on purpose:** run with `data=nonexistent`. Hydra's error lists every valid option in `conf/data/`.

---

# 9. What this means for your project

- To repeat a run anywhere, you need **the final `cfg`**, not the recipe book: that is what the `run_config` artifact holds (`config.yaml` after all four layers, plus `provenance.json`).
- To load it, point Hydra's **starting file** at it: `python -m src.training.train --config-path /abs/path/run_config --config-name config`. `--config-path` replaces `conf/` as the starting point. (`--config-dir` only *adds* a folder; Hydra still finds `conf/config.yaml` first and silently trains the repo defaults. This corrects what I told you earlier in the session.)
- Everything else in this guide stays true: the decorator builds `cfg`, `main` passes it down, each part reads its section.
