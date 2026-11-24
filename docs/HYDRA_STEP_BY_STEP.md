# Hydra and OmegaConf step by step, using this repo

## How to use this guide

This guide teaches the two config libraries of the project **on their own**, before ClearML or training. There are
ten short lessons, each with **one** idea, a script in `docs/learn_hydra/`, and a pointer to the same idea in your real
`conf/` and `src/`.

- **OmegaConf** (lessons 1-4): the **config object**. It holds the settings, works out `${...}` references, merges
  layers, and refuses typos.
- **Hydra** (lessons 5-9): built **on top of** OmegaConf. It finds the YAML files, assembles them from the
  `defaults:` list, applies `key=value` from the command line, and gives each run an output folder.

**The running example.** A practice config in `docs/learn_hydra/conf/`, a tiny copy of your real `conf/`:

```
docs/learn_hydra/conf/
  config.yaml          defaults: data=road, loss=default, arch=conv; seed, train, sweep, model, task_name
  data/_base.yaml      root, in_channels 3, divide_by 255          (like conf/data/_oem_base.yaml)
  data/road.yaml       name road,     classes {road: [4]}          (like conf/data/oem_road.yaml)
  data/building.yaml   name building, classes {building: [8]}
  loss/default.yaml    bce 0.5, dice 0.5, pos_weight null          (like conf/loss/default.yaml)
  loss/road.yaml       bce 0.3, dice 0.7, pos_weight 3.0           (like conf/loss/road.yaml)
  arch/conv.yaml       @package model: _target_ torch.nn.Conv2d    (like conf/architecture/unet.yaml)
  preset/quick.yaml    @package _global_: train.epochs 2, sweep.tta [none]
```

You will watch one config change from step to step: a road run with 30 epochs, then building, then the road loss, then
2 epochs, then turned into a real `torch.nn.Conv2d`.

**Every output in this guide is real.** Each script was run on this Mac on 2026-11-23 with the project's Python
(Hydra 1.3.8, OmegaConf 2.3.1). Nothing here talks to ClearML. Run them yourself from the repo root:
`.venv/bin/python docs/learn_hydra/<script> ...`. "Break it" exercises were not run: predict first, then try.

The repo-specific walk-through of your real `conf/config.yaml` into `train.py` is `CONFIG_TO_TRAIN.md`. Read it
**after** this guide.

| Lesson | Library | The one idea | Script |
|---|---|---|---|
| 0 | both | who does what | — |
| 1 | OmegaConf | `DictConfig`: dots, brackets, missing keys | `lesson_1_dictconfig.py` |
| 2 | OmegaConf | `${...}` interpolation and the `len` resolver | `lesson_2_interpolation.py` |
| 3 | OmegaConf | merge (later wins) and struct mode (typos fail) | `lesson_3_merge_struct.py` |
| 4 | OmegaConf | getting values out: `to_container`, `select`, `is_config`, `save` | `lesson_4_getting_out.py` |
| 5 | Hydra | `@hydra.main`: a script that builds `cfg`, and its output folder | `lesson_5_app.py` |
| 6 | Hydra | config groups, the defaults list, `_self_`, `@package` | `lesson_5_app.py` |
| 7 | Hydra | the override grammar: `=`, `+`, `~`, lists, and its errors | `lesson_5_app.py` |
| 8 | Hydra | `compose`: the same config without the decorator (and `recompose`) | `lesson_8_compose.py` |
| 9 | Hydra | `_target_` + `instantiate`: config becomes an object | `lesson_9_instantiate.py` |
| 10 | both | every call in your own code | `lesson_10_map.py` |

---

## Lesson 0: who does what

```
 YAML files in conf/          HYDRA                                 OMEGACONF                      YOUR CODE
 ───────────────────          ─────                                 ─────────                      ─────────
 config.yaml           ──>    reads the defaults: list,      ──>    merges the pieces into ONE  ──> main(cfg)
 data/road.yaml               finds data/road.yaml, ...             DictConfig, keeps ${...},       cfg.train.epochs
 loss/default.yaml            applies key=value from the            sets struct mode                cfg.data.classes
 ...                          command line, makes outputs/...
```

- A **YAML file** is plain text: indentation means "inside".
- **OmegaConf** turns YAML (or a dict) into a **`DictConfig`**: an object you read with dots, that understands
  `${...}`, can be merged with another, and can be locked against typos.
- **Hydra** decides **which** YAML files to load and in which order, applies your command-line changes, and calls
  your function with the finished `DictConfig`.

> **In layman's terms:** the YAML files are index cards. OmegaConf is the binder that clips cards together and lets
> one card say "same as on card 3". Hydra is the assistant who reads your order ("road, with the road loss, 5
> epochs"), pulls the right cards from the drawer, and hands you the binder.

**Why a config library at all, and not `argparse` or constants in the code?** Your project has about 150 settings in
groups (data, loss, model, export...). With `argparse` each one is a flag and there is no way to say "switch the whole
data block to building". Constants in code mean a commit for every experiment. Hydra lets one word (`data=building`)
swap a whole file, and records exactly what each run used.

**Check your understanding.** *Which library would complain about `cfg.train.epochz` (a typo) when your code reads
it?* Answer: **OmegaConf** (struct mode, lesson 3). Hydra only builds the object; reading it is OmegaConf.

---

## Lesson 1 (OmegaConf): the config object

### The one idea

`OmegaConf.create(dict or YAML text)` and `OmegaConf.load(file)` give a **`DictConfig`**. It looks like a dict, but
you can read it with **dots**, and a missing key is an **error**, not `None`.

### The script: `docs/learn_hydra/lesson_1_dictconfig.py`

```python
from omegaconf import OmegaConf

cfg = OmegaConf.create({"train": {"epochs": 30, "batch_size": 8}, "data": {"classes": {"road": [4]}}})
print(type(cfg).__name__)                                          # not a dict
print(cfg.train.epochs, cfg["train"]["batch_size"], cfg.data.classes.road)   # dots or brackets
cfg.train.epochs = 5                                               # change a value
print(OmegaConf.to_yaml(cfg))
try:
    print(cfg.train.lr)                                            # a key that is not there
except Exception as e:
    print(type(e).__name__ + ":", str(e).splitlines()[0])

road = OmegaConf.load("docs/learn_hydra/conf/loss/road.yaml")     # a YAML file, read by OmegaConf alone
print(OmegaConf.to_yaml(road))
```

### Output *(run here)*

```
DictConfig
30 8 [4]
train:
  epochs: 5
  batch_size: 8
data:
  classes:
    road:
    - 4

ConfigAttributeError: Missing key lr
defaults:
- default
- _self_
bce_weight: 0.3
dice_weight: 0.7
pos_weight: 3.0
```

**How to read it:**
- `cfg.train.epochs` and `cfg["train"]["batch_size"]` are the same kind of access. Dots are what your code uses
  (`cfg.data.classes`, `cfg.train.batch_size`).
- `[4]` is a `ListConfig` (OmegaConf's list), printed like a list.
- `cfg.train.lr` raised **`ConfigAttributeError: Missing key lr`**. A plain dict's `.get("lr")` would have given
  `None` and the bug would show up much later.
- **The last block is the surprise:** OmegaConf read `loss/road.yaml` and kept `defaults: [default, _self_]` as an
  ordinary list. OmegaConf does **not** know what a defaults list means. Only **Hydra** does (lesson 6). That is the
  line between the two libraries.

**Same thing in your code:** `src/orchestration/pipeline.py:95` reads `pipeline/pipeline_oem.yaml` with
`OmegaConf.load` (no Hydra: that file has no defaults list), and then reads `cfg.classes`, `cfg.steps` with dots.

**Check your understanding.** *`cfg.data.classes.road` printed `[4]`. Why a list and not just `4`?*
Answer: one class can cover several ids. Your old vegetation was `[5, 7]` (tree + agriculture).

**Break it:** `OmegaConf.create({"a": 1}).a.b`. Predict: which error, and what does it say about `int`?

---

## Lesson 2 (OmegaConf): `${...}` interpolation and a custom resolver

### The one idea

A value written as **`${path}`** is a reference to another key. It is stored **as text** and worked out **when it is
read**, so it always follows the current value. A **resolver** is a named function you can call inside `${...}`:
your project registers one called `len`.

### The script: `docs/learn_hydra/lesson_2_interpolation.py`

```python
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("len", lambda x: len(x) if x else 1, replace=True)   # as in src/__init__.py:4

cfg = OmegaConf.create("""
data:
  name: road
  in_channels: 3
  classes: {road: [4]}
model:
  in_channels: ${data.in_channels}
  out_channels: ${len:${data.classes}}
task_name: ${data.name}-run
""")
print(cfg.model.in_channels, cfg.model.out_channels, cfg.task_name)
print(OmegaConf.to_yaml(cfg.model))                     # stored as text
print(OmegaConf.to_yaml(cfg.model, resolve=True))       # resolved

cfg.data.classes = {"road": [4], "building": [8]}       # change the source ...
print("after adding building:", cfg.model.out_channels) # ... the interpolation follows (worked out when read)

broken = OmegaConf.create({"task_name": "${data.nam}-run", "data": {"name": "road"}})
try:
    print(broken.task_name)
except Exception as e:
    print(type(e).__name__ + ":", str(e).splitlines()[0])
```

### Output *(run here)*

```
3 1 road-run
in_channels: ${data.in_channels}
out_channels: ${len:${data.classes}}

in_channels: 3
out_channels: 1

after adding building: 2
InterpolationKeyError: Interpolation key 'data.nam' not found
```

### Worked by hand: `${len:${data.classes}}`

Steps: (1) the inner `${data.classes}` is read first, (2) its value is passed to the `len` function, (3) `len`
returns the count, or **1** if the value is empty or null.

| `data.classes` | Inner value | `len(...)` | `out_channels` |
|---|---|---|---|
| `{road: [4]}` (road) | 1 entry | 1 | **1** |
| `{road: [4], building: [8]}` | 2 entries | 2 | **2** (the output above) |
| `{road: [4], building: [8], water: [6], tree: [5]}` (like `data=oem`) | 4 entries | 4 | 4 |
| edge: `null` (like `conf/data/buildings.yaml`, binary masks) | empty | `if x` is false | **1** |

**How to read it:**
- `to_yaml(cfg.model)` printed the **text** `${data.in_channels}`; with `resolve=True` it printed `3`. Nothing is
  copied when the config is built: the value is looked up when someone reads it.
- After adding `building`, `out_channels` became 2 with no code change: the reference followed the source.
- A typo inside `${...}` (`data.nam`) fails **when read**, with `InterpolationKeyError`, not when created.

**Same thing in your code:** `conf/config.yaml:15-17` (`model.in_channels: ${data.in_channels}`,
`model.classes: ${len:${data.classes}}`) and `conf/config.yaml:86` (`task_name: ${model.arch}-${model.encoder_name}`,
which is why your train base Task is called `Unet-resnet34`). The resolver is registered once in `src/__init__.py:4`,
so it exists before any config is read.

**Why interpolation, and not just typing `in_channels: 3` twice?** Then a 4-band dataset (RGB + near-infrared)
would need two edits, and forgetting one gives a model that crashes on the first batch. With `${data.in_channels}`,
the data file is the only place that says how many bands there are.

**Check your understanding.** *Where does `${len:...}` live in OmegaConf's world: is `len` built in?*
Answer: **no.** It is your project's own resolver (`src/__init__.py:4`). Without it, reading the key fails
*(run here, a config with `${len:${a}}` and no resolver registered)*:

```
UnsupportedInterpolationType: Unsupported interpolation type len
```

That is why every lesson script registers it, and why your scripts import from `src` (which runs `src/__init__.py`).

**Break it:** remove the `register_new_resolver` line from the script and run it. Read the error on the first
`print`.

---

## Lesson 3 (OmegaConf): merge, and struct mode

### The one idea

- **`OmegaConf.merge(a, b, c)`**: combine configs from left to right; for every key, **the later one wins**. A
  **list is replaced**, not extended.
- **Struct mode** (`OmegaConf.set_struct(cfg, True)`): the config refuses keys it does not already have, so a typo is
  an error. **Hydra turns struct mode on** for every config it builds.

Hydra's whole job (lesson 6) is a series of merges: the defaults, in order, then your command line.

### The script: `docs/learn_hydra/lesson_3_merge_struct.py`

```python
from omegaconf import OmegaConf

default = OmegaConf.create({"loss": {"bce_weight": 0.5, "dice_weight": 0.5, "pos_weight": None},
                            "sweep": {"tta": ["none", "flip", "d4"]}})
road = OmegaConf.create({"loss": {"bce_weight": 0.3, "dice_weight": 0.7, "pos_weight": 3.0}})
cli = OmegaConf.from_dotlist(["loss.bce_weight=0.4", "sweep.tta=[none]"])     # like a command line

cfg = OmegaConf.merge(default, road, cli)               # left to right: the later one wins
print(OmegaConf.to_yaml(cfg))

OmegaConf.set_struct(cfg, True)                         # Hydra does this to every config it builds
for attempt in ("cfg.loss.bce_wieght = 0.1",
                "OmegaConf.merge(cfg, OmegaConf.from_dotlist(['loss.focal=1']))"):
    try:
        exec(attempt)
        print("accepted:", attempt)
    except Exception as e:
        print(f"{attempt}\n  -> {type(e).__name__}: {str(e).splitlines()[0]}")
```

### Output *(run here)*

```
loss:
  bce_weight: 0.4
  dice_weight: 0.7
  pos_weight: 3.0
sweep:
  tta:
  - none

cfg.loss.bce_wieght = 0.1
  -> ConfigAttributeError: Key 'bce_wieght' is not in struct
OmegaConf.merge(cfg, OmegaConf.from_dotlist(['loss.focal=1']))
  -> ConfigKeyError: Key 'focal' is not in struct
```

### Worked by hand: who wins each key

| Key | `default` | `road` | `cli` | Result | Why |
|---|---|---|---|---|---|
| `loss.bce_weight` | 0.5 | 0.3 | 0.4 | **0.4** | the last one that sets it |
| `loss.dice_weight` | 0.5 | 0.7 | — | **0.7** | `cli` does not set it |
| `loss.pos_weight` | null | 3.0 | — | **3.0** | |
| `sweep.tta` | [none, flip, d4] | — | [none] | **[none]** | a list is **replaced**, not merged |

**Same thing in your code:**
- Hydra merges `conf/loss/default.yaml`, then `conf/loss/road.yaml` (`defaults: [default, _self_]`), then your
  command line: exactly the three layers above.
- `src/orchestration/pipeline.py:101`: `OmegaConf.merge(cfg[key], dict(...))` merges your `--param key=value` flags
  into the pipeline YAML's `params`.
- The struct error you just saw is the same one in `CONFIG_TO_TRAIN.md` section 6 (`train.epochz=5`).

**Why lists are replaced:** "merge `[none]` into `[none, flip, d4]`" has no single right answer (append? keep
unique?). Replacing means `sweep.tta=[none]` does what it says.

**Check your understanding.** *You merge `default`, then `cli`, then `road` (road last). What is `bce_weight`?*
Answer: **0.3**. Order is everything: the last writer wins, so the road file would override your command line. Hydra
always puts the command line **last** for that reason.

**Break it:** change the order in the script to `merge(default, cli, road)` and predict each row of the table first.

---

## Lesson 4 (OmegaConf): getting values out

### The one idea

Four calls take values **out** of a `DictConfig`, for code that is not OmegaConf-aware (PyTorch, JSON, ClearML):

| Call | Gives |
|---|---|
| `OmegaConf.to_container(cfg, resolve=True)` | plain Python `dict` / `list`, `${...}` worked out |
| `OmegaConf.select(cfg, "a.b.c", default=...)` | one value by a **dotted string**; missing gives `None` (or the default), no error |
| `OmegaConf.is_config(x)` | `True` if `x` is a block (`DictConfig` / `ListConfig`), `False` for a single value |
| `OmegaConf.save(cfg, path, resolve=True)` / `load(path)` | a YAML file, and back |

### The script: `docs/learn_hydra/lesson_4_getting_out.py`

```python
import tempfile
from pathlib import Path

from omegaconf import OmegaConf

OmegaConf.register_new_resolver("len", lambda x: len(x) if x else 1, replace=True)
cfg = OmegaConf.create({"data": {"classes": {"road": [4]}}, "model": {"in_channels": 3, "out_channels": "${len:${data.classes}}"},
                        "loss": {"pos_weight": None}})

plain = OmegaConf.to_container(cfg, resolve=True)                 # plain dicts and lists, ${...} worked out
print(type(plain).__name__, plain)

print(OmegaConf.select(cfg, "model.out_channels"),               # a dotted path as a string
      OmegaConf.select(cfg, "model.nope"),                        # missing -> None, no error
      OmegaConf.select(cfg, "model.nope", default="-"))
print(OmegaConf.is_config(OmegaConf.select(cfg, "data")),         # a block of keys?
      OmegaConf.is_config(OmegaConf.select(cfg, "model.in_channels")))   # or one value?

path = Path(tempfile.mkdtemp()) / "config.yaml"
OmegaConf.save(cfg, path, resolve=True)                           # what train.py does for run_config/
print(path.read_text())
print("loaded back equal:", OmegaConf.load(path) == OmegaConf.create(plain))
```

### Output *(run here)*

```
dict {'data': {'classes': {'road': [4]}}, 'model': {'in_channels': 3, 'out_channels': 1}, 'loss': {'pos_weight': None}}
1 None -
True False
data:
  classes:
    road:
    - 4
model:
  in_channels: 3
  out_channels: 1
loss:
  pos_weight: null

loaded back equal: True
```

**How to read it:**
- `to_container` gave a real `dict`, with `out_channels: 1` (resolved) and `None` for null.
- `select("model.nope")` gave `None`: **no error**, unlike `cfg.model.nope` in lesson 1. Use it when a key may
  legitimately be absent.
- `is_config`: `data` is a block (`True`), `model.in_channels` is one value (`False`).
- `save(..., resolve=True)` wrote numbers, not `${...}`: the file stands on its own.

**Same thing in your code:**

| Call | Where | Why there |
|---|---|---|
| `to_container(cfg, resolve=True)` | `clearml_utils.py:148, 151`, `metadata.py:64` | ClearML and JSON need plain dicts |
| `select` + `is_config` | `clearml_utils.py:138-139` | build the ClearML Overrides from the tunable keys; a key that is a whole block (for example `data` after a composed run) is left out, because a block is not a `key=value` override |
| `save(..., resolve=True)` | `train.py:67` (`run_config/config.yaml`), `train.py:117` | a run's config that works without the resolvers or the other files |
| `create(to_container(..., resolve=True))` | `export_onnx.py:177, 199` | freeze every `${...}` to a value before changing `encoder_weights` |

**Why `resolve=True` when saving?** Unresolved, the file would say `classes: ${len:${data.classes}}`, which only works
if the `len` resolver is registered and every referenced key is in the same file. Resolved, it is plain YAML anyone
can read.

**Check your understanding.** *`OmegaConf.select(cfg, "loss.pos_weight")` returns `None`. Is the key missing?*
Answer: **you cannot tell.** The key exists with value null, and a missing key also gives `None`. Use
`"pos_weight" in cfg.loss` to tell them apart.

**Break it:** save without `resolve=True` and read the file. Then load it in a fresh Python without registering
`len`, and read `out_channels`.

---

## Lesson 5 (Hydra): `@hydra.main`, a script that builds `cfg`

### The one idea

Put **`@hydra.main(config_path=..., config_name=...)`** on a function. When the script runs, Hydra builds the config
from the files and the command line, creates an **output folder** for this run, and calls your function with `cfg`.

```
python lesson_5_app.py train.epochs=5
  │ Hydra: read conf/config.yaml + its defaults list (lesson 6), merge, apply train.epochs=5 (lesson 7)
  │ Hydra: make outputs/<date>/<time>/ and .hydra/{config,hydra,overrides}.yaml
  └> main(cfg)
```

### The script: `docs/learn_hydra/lesson_5_app.py` (used again in lessons 6 and 7)

```python
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

OmegaConf.register_new_resolver("len", lambda x: len(x) if x else 1, replace=True)


@hydra.main(config_path="conf", config_name="config", version_base="1.3")   # conf/ next to this file
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg, resolve=True))
    hc = HydraConfig.get()                                                  # what Hydra knows about this run
    print("choices:", {k: v for k, v in hc.runtime.choices.items() if not k.startswith("hydra")})
    print("overrides:", list(hc.overrides.task))
    print("output dir:", hc.runtime.output_dir)


if __name__ == "__main__":
    main()
```

### Output, no arguments *(run here)*

```
data:
  root: ./data/oem_416
  in_channels: 3
  divide_by: 255.0
  name: road
  classes:
    road:
    - 4
loss:
  bce_weight: 0.5
  dice_weight: 0.5
  pos_weight: null
model:
  _target_: torch.nn.Conv2d
  kernel_size: 3
  padding: 1
  in_channels: 3
  out_channels: 1
seed: 42
train:
  epochs: 30
  batch_size: 8
sweep:
  tta:
  - none
  - flip
  - d4
task_name: road-run

choices: {'arch': 'conv', 'loss': 'default', 'data': 'road'}
overrides: []
output dir: /Users/khoocheekuang/Desktop/chisel_pipeline_new/outputs/2026-11-23/22-42-24
```

**How to read it:**
- `data:` holds `_base.yaml` **and** `road.yaml` together; `loss:` came from `loss/default.yaml`; `model:` holds
  `arch/conv.yaml` plus the two keys from `config.yaml`. Lesson 6 explains how.
- `choices` is which file Hydra picked in each group. Your `init_clearml` reads exactly this
  (`hc.runtime.choices`, `clearml_utils.py:135`) to write `Overrides/data = oem_road` and not the whole data block.
- `overrides: []`: nothing on the command line.

### The output folder *(listed here)*

```
outputs/2026-11-23/22-42-24:
.hydra
lesson_5_app.log

outputs/2026-11-23/22-42-24/.hydra:
config.yaml
hydra.yaml
overrides.yaml
```

| File | Holds |
|---|---|
| `.hydra/config.yaml` | the composed `cfg`, before your code changes anything |
| `.hydra/overrides.yaml` | the command-line overrides of this run |
| `.hydra/hydra.yaml` | Hydra's own settings for the run (choices, paths, ...) |
| `lesson_5_app.log` | the Python `logging` output (empty here: the script only uses `print`) |

### Output, with `train.epochs=5` *(run here; the YAML print is cut)*

```
choices: {'arch': 'conv', 'loss': 'default', 'data': 'road'}
overrides: ['train.epochs=5']
output dir: /Users/khoocheekuang/Desktop/chisel_pipeline_new/outputs/2026-11-23/22-42-24
```

and in that folder: `.hydra/overrides.yaml` is `- train.epochs=5`, and `.hydra/config.yaml` line 21 is `epochs: 5`.

**Something to notice:** both runs printed the **same** output folder, `22-42-24`. They started within the same
second, and the default folder name is `outputs/<date>/<HH-MM-SS>`, so the second run wrote over the first one's
`.hydra/` files. In practice runs are minutes apart; just know that the folder name is the start time to the second.

**Same thing in your code:** every entry point has the decorator: `train.py:110`, and the four gates
(`domain_check.py:21`, `label_check.py:20`, `leakage_check.py:56`, `serve_gate.py:79`), all with
`config_path="../../conf"` (relative to the script's folder). `train.py:112` takes the output folder from
`HydraConfig.get().runtime.output_dir`; every file of a run (checkpoints, ONNX, metadata) goes there, and `outputs/`
is in `.gitignore`.

**Why `version_base="1.3"`?** It pins Hydra's behaviour to version 1.3. Without it Hydra prints a warning and uses
older defaults (for example, changing the working directory to the output folder).

**Check your understanding.** *You run `train.py` with `train.epochs=5`, and a ClearML clone later changes epochs to
50. What does `.hydra/config.yaml` say?*
Answer: **5**. Hydra wrote it before ClearML changed anything. `run_config/config.yaml` (lesson 4's `save`, after all
changes) says 50 (`CONFIG_TO_TRAIN.md` section 5).

---

## Lesson 6 (Hydra): config groups, the defaults list, `_self_`, `@package`

### The one idea

- A **config group** is a **folder** of alternatives: `conf/data/` holds `road.yaml`, `building.yaml`. Choosing
  `data=building` loads `data/building.yaml` **into the key `data`**.
- The **defaults list** (`defaults:` at the top of a file) says which files to merge, **in order**.
- **`_self_`** is "this file's own keys". Its position decides whether this file's keys come before or after the
  others (later wins, lesson 3).
- **`# @package ...`** (first line of a group file) says **where** its keys land, if not in the group's own key.

### The defaults list, as Hydra sees it *(run here: `lesson_5_app.py --info defaults`)*

```
Defaults List
*************
| Config path                 | Package             | _self_ | Parent       |
------------------------------------------------------------------------------
| hydra/output/default        | hydra               | False  | hydra/config |
| ...  (8 rows of Hydra's own settings) ...                                  |
| hydra/config                | hydra               | True   | <root>       |
| data/_base                  | data                | False  | data/road    |
| data/road                   | data                | True   | config       |
| loss/default                | loss                | False  | config       |
| arch/conv                   | model               | False  | config       |
| config                      |                     | True   | <root>       |
------------------------------------------------------------------------------
```

**How to read it, top to bottom = merge order (later wins):**

| Row | Comes from | Lands in | Why |
|---|---|---|---|
| `data/_base` | `data/road.yaml`'s own `defaults: [_base, _self_]` (Parent = `data/road`) | `data` | a group file can have its own defaults |
| `data/road` | `config.yaml`: `- data: road` | `data` | after `_base`, so road's keys win |
| `loss/default` | `- loss: default` | `loss` | |
| `arch/conv` | `- arch: conv` | **`model`**, not `arch` | its first line is `# @package model` |
| `config` | `config.yaml` itself (`_self_` last) | top level | its keys win over all the groups |

`_self_` is last in `config.yaml`, so `model.in_channels` and `model.out_channels` from `config.yaml` are **added**
to the `model` block that `arch/conv.yaml` started. That is why lesson 5's `model:` shows `_target_`, `kernel_size`,
`padding` (from the file) **and** `in_channels`, `out_channels` (from `config.yaml`).

### Switching a group *(run here, `--cfg job --resolve` prints the config without running `main`)*

`lesson_5_app.py data=building --cfg job --resolve` (first lines and `task_name`):

```
data:
  root: ./data/oem_416
  in_channels: 3
  divide_by: 255.0
  name: building
  classes:
    building:
    - 8
task_name: building-run
```

`lesson_5_app.py data=building loss=road --cfg job --resolve` (the `loss` block and `task_name`):

```
loss:
  bce_weight: 0.3
  dice_weight: 0.7
  pos_weight: 3.0
task_name: building-run
```

One word swapped the whole `data` block, and `task_name` followed through its `${data.name}` (lesson 2).

### `@package _global_`: a file that changes keys anywhere *(run here)*

`preset/quick.yaml` starts with `# @package _global_`, so its keys land at the **top** level, not under `preset`.
It is not in the defaults list, so it is **added** with `+` (lesson 7): `lesson_5_app.py +preset=quick --cfg job --resolve`

```
train:
  epochs: 2
  batch_size: 8
sweep:
  tta:
  - none
task_name: road-run
```

One choice changed keys in **two** blocks (`train.epochs` and `sweep.tta`); `batch_size` kept its value (merge,
not replace).

### Same thing in your code

| | Practice | Your `conf/` |
|---|---|---|
| Groups | `data/`, `loss/`, `arch/`, `preset/` | `architecture/`, `encoder/`, `loss/`, `data/`, `preflight/`, `serve/` |
| Defaults list | `config.yaml:2-6` | `conf/config.yaml:3-10` (`architecture: unet`, `encoder: resnet34_imagenet`, `data: loveda`, ...) |
| A group file with its own defaults | `data/road.yaml` → `_base` | `conf/data/oem_road.yaml` → `_oem_base`; `conf/loss/road.yaml` → `default` |
| `@package model` | `arch/conv.yaml` | all 4 files in `conf/architecture/` (`unet.yaml`: `_target_`, `arch`, `decoder_channels`) |
| `@package _global_` | `preset/quick.yaml` | all 7 files in `conf/encoder/`: they set `model.encoder_name` **and** `pretrain.source`, two blocks at once |

**Why groups and not one big file per experiment?** Your pipeline needs 4 classes x several architectures x
encoders. As whole files that is dozens of near-copies; as groups it is `data=oem_road architecture=unet
encoder=resnet34_imagenet loss=road`, and a fix in `_oem_base.yaml` reaches every OEM class at once.

**Check your understanding.** *Why does `conf/encoder/resnet34_imagenet.yaml` need `@package _global_`, when
`unet.yaml` manages with `@package model`?*
Answer: the encoder file sets keys in **two** places, `model.encoder_name` / `model.encoder_weights` **and**
`pretrain.source`. `@package model` could only reach `model`; `_global_` lets the file write full paths from the top.

**Break it:** move `- _self_` to the **top** of the practice `config.yaml`'s defaults list, then run `--cfg job`.
Predict: do `model.in_channels` and `out_channels` survive? (They are only in `config.yaml`, so nothing overrides
them; now try adding `in_channels: 1` to `arch/conv.yaml` and predict again.) Put `_self_` back afterwards.

---

## Lesson 7 (Hydra): the override grammar

### The one idea

Everything after the script name is an **override**, applied **after** the defaults (the command line always wins).
Five forms cover almost everything:

| Form | Meaning | Example |
|---|---|---|
| `key=value` | change a key that exists | `train.epochs=5` |
| `group=option` | pick another file in a group | `data=building` |
| `+key=value` | **add** a key (or a group) that is not there | `+train.lr=0.001`, `+preset=quick` |
| `~key` | **delete** a key | `'~seed'` |
| `key=[a,b]` | a list (quote it in zsh) | `'sweep.tta=[none,flip]'` |

### Every form, run *(run here with `--cfg job --resolve`; only the lines that change are shown)*

| Command line | Result | Exit |
|---|---|---|
| `train.epochs=5` | `epochs: 5` | 0 |
| `+train.lr=0.001` | `train:` now has `epochs: 30`, `batch_size: 8`, **`lr: 0.001`** | 0 |
| `'~seed'` | the key `seed` is gone (no line mentions it) | 0 |
| `'sweep.tta=[none,flip]'` | `tta: [none, flip]` | 0 |
| `train.epochs=five` | `epochs: five` (**accepted**, see below) | 0 |
| `train.epochz=5` | refused (struct mode) | 1 |
| `data=roads` | refused (no such file) | 1 |
| `preset=quick` (no `+`) | refused (not in the defaults list) | 1 |
| `'sweep.tta=[none'` | refused (grammar) | 1 |

### The four refusals, word for word *(run here)*

```
$ python docs/learn_hydra/lesson_5_app.py train.epochz=5 --cfg job
Could not override 'train.epochz'.
To append to your config use +train.epochz=5
Key 'epochz' is not in struct
    full_key: train.epochz
    object_type=dict
```

```
$ python docs/learn_hydra/lesson_5_app.py data=roads --cfg job
In 'config': Could not find 'data/roads'

Available options in 'data':
	_base
	building
	road
Config search path:
	provider=hydra, path=pkg://hydra.conf
	provider=main, path=file:///Users/khoocheekuang/Desktop/chisel_pipeline_new/docs/learn_hydra/conf
	provider=schema, path=structured://
```

```
$ python docs/learn_hydra/lesson_5_app.py preset=quick --cfg job
Could not override 'preset'. No match in the defaults list.
To append to your default list use +preset=quick
```

```
$ python docs/learn_hydra/lesson_5_app.py 'sweep.tta=[none' --cfg job
no viable alternative at input '[none'
See https://hydra.cc/docs/1.2/advanced/override_grammar/basic for details
```

Every refusal says what to do instead (`use +train.epochz=5`, the list of options). `_base` appears among the
options of `data`: Hydra lists every file, even ones only meant to be included by others. That is why your repo names
them with a leading underscore (`_oem_base`, `_loveda_base`) and says "not selectable on its own" in the file.

### Two traps *(run here)*

**`train.epochs=five` is accepted.** The practice config is plain YAML, so Hydra knows the key but not its **type**:
it stored the text `five`. The error only comes when the code does `range(cfg.train.epochs)`. (Typed configs, called
*structured configs* in Hydra, would refuse it; your project does not use them.)

**zsh and brackets.** Without quotes, zsh tries to treat `[none,flip]` as a file pattern before Python sees it:

```
zsh:1: no matches found: sweep.tta=[none,flip]
```

Quote any override with `[`, `]` or `~`: `'sweep.tta=[none,flip]'`, `'~seed'` (as `README.md` says for
`'sweep.tta=[none]'`).

**Same thing in your code:** every `python -m src.training.train data=oem_road loss=road train.epochs=2` you type uses
this grammar. The ClearML side writes the **same** grammar: `recompose` turns each changed Override into
`f"{k}={_quote(_fmt(v))}"` (`clearml_utils.py:109`), and `_quote` (lines 98-102) adds the quotes that values with `[`,
`,`, `:` or spaces need.

**Why `+` for new keys instead of just accepting them?** Because of `train.epochz=5`: without the rule, a typo would
silently add a key nothing reads, and you would train 30 epochs thinking it was 5.

**Check your understanding.** *`+train.epochz=5` is accepted. How many epochs does `train.py` run?*
Answer: **30.** The key `epochz` now exists, but no code reads it (`CONFIG_TO_TRAIN.md` section 6 shows this on the
real repo).

**Break it:** `lesson_5_app.py 'train.epochs=5' 'train.epochs=7' --cfg job`. Predict: an error for setting a key
twice, or the last one wins?

---

## Lesson 8 (Hydra): `compose`, the same config without the decorator

### The one idea

`@hydra.main` builds **one** config, once, at the start of a script. To build a config **anywhere else** (in a test,
in a helper, or a second time with different values), use:

```python
with initialize_config_dir(config_dir="<absolute path of conf/>", version_base="1.3"):
    cfg = compose("config", overrides=["data=road", "loss=road"])
```

Same files, same defaults, same grammar; no output folder, no decorator.

### The script: `docs/learn_hydra/lesson_8_compose.py`

```python
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("len", lambda x: len(x) if x else 1, replace=True)
conf = str(Path(__file__).resolve().parent / "conf")             # must be an absolute path

with initialize_config_dir(config_dir=conf, version_base="1.3"):
    road = compose("config", overrides=["data=road", "loss=road"])
    building = compose("config", overrides=["data=building"])
    print("road    :", road.task_name, dict(road.loss), road.model.out_channels)
    print("building:", building.task_name, dict(building.loss), building.model.out_channels)

    # what init_clearml's recompose does: the original command line, minus the keys ClearML changed, plus their new values
    cli = ["train.epochs=5", "data=road"]
    changed = {"data": "building", "loss": "road"}                # pretend these came back from the ClearML Overrides
    kept = [o for o in cli if o.split("=")[0] not in changed]
    final = compose("config", overrides=kept + [f"{k}={v}" for k, v in changed.items()])
    print("recompose overrides:", kept + [f"{k}={v}" for k, v in changed.items()])
    print("recomposed:", final.task_name, "epochs", final.train.epochs, "bce", final.loss.bce_weight)
```

### Output *(run here)*

```
road    : road-run {'bce_weight': 0.3, 'dice_weight': 0.7, 'pos_weight': 3.0} 1
building: building-run {'bce_weight': 0.5, 'dice_weight': 0.5, 'pos_weight': None} 1
recompose overrides: ['train.epochs=5', 'data=building', 'loss=road']
recomposed: building-run epochs 5 bce 0.3
```

### Worked by hand: the recompose

| Step | Value |
|---|---|
| Original command line (`hc.overrides.task`) | `train.epochs=5`, `data=road` |
| Keys ClearML changed | `data` → `building`, `loss` → `road` |
| Drop the changed keys from the command line | `train.epochs=5` (the old `data=road` is removed) |
| Add the new values at the end | `train.epochs=5`, `data=building`, `loss=road` |
| Result | `building-run`, epochs **5** (kept from the command line), bce **0.3** (from `loss=road`) |

Edge case: if `data=road` had **not** been removed, the list would have `data=road` and `data=building`, and you would
be relying on "the last one wins" (the break-it of lesson 7). Removing it makes the result clear.

**Same thing in your code:**
- `recompose` in `src/common/clearml_utils.py:105-109`: exactly the four steps above, with `hydra.compose` inside
  the already-running Hydra app (so no `initialize_config_dir` is needed there).
- `compose_config` in `src/export_onnx.py:38-46`: uses `compose` directly when Hydra is already running, and wraps it
  in `initialize_config_dir` when called from a plain script (`python -m src.export_onnx --random ...`).
- `src/gates/production_shift.py:114-117` and the tests (`tests/test_offline.py`, `tests/test_freeze_init.py`) build
  configs the same way.

**Why not call the `@hydra.main` function again?** It runs once per process, owns the output folder and parses
`sys.argv`. `compose` is the side door for "give me the config for these overrides" with none of that.

**Check your understanding.** *Inside `initialize_config_dir`, why must `config_dir` be absolute?*
Answer: that is the API's rule. With `config_dir="docs/learn_hydra/conf"` *(run here)*:

```
HydraException: initialize_config_dir() requires an absolute config_dir as input
```

`config_path` in `@hydra.main` is the other way round: relative to the script's folder. The lesson script builds the
absolute path from `__file__`, like `export_onnx.py:45` does with `Path(__file__).resolve().parents[1] / "conf"`.

**Break it:** in `lesson_8_compose.py`, compose with `overrides=["data=building", "data=road"]`. Predict which data
block you get.

---

## Lesson 9 (Hydra): `_target_` and `instantiate`, config becomes an object

### The one idea

A block with a **`_target_`** key names a Python function or class. **`instantiate(block)`** imports it and calls it,
with the block's other keys as its arguments. So a YAML file can say **which** model to build.

```
model:                                   instantiate(cfg.model)
  _target_: torch.nn.Conv2d       ──>    torch.nn.Conv2d(kernel_size=3, padding=1, in_channels=3, out_channels=1)
  kernel_size: 3
  padding: 1
  in_channels: 3        (from ${data.in_channels})
  out_channels: 1       (from ${len:${data.classes}})
```

### The script: `docs/learn_hydra/lesson_9_instantiate.py`

```python
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("len", lambda x: len(x) if x else 1, replace=True)
with initialize_config_dir(config_dir=str(Path(__file__).resolve().parent / "conf"), version_base="1.3"):
    cfg = compose("config")

print(OmegaConf.to_yaml(cfg.model, resolve=True))
model = instantiate(cfg.model)            # = torch.nn.Conv2d(in_channels=3, out_channels=1, kernel_size=3, padding=1)
print(model)
print("output:", tuple(model(torch.rand(1, 3, 8, 8)).shape))

with initialize_config_dir(config_dir=str(Path(__file__).resolve().parent / "conf"), version_base="1.3"):
    two = compose("config", overrides=["+data.classes.building=[8]"])          # one more class
print("two classes ->", instantiate(two.model))
```

### Output *(run here)*

```
_target_: torch.nn.Conv2d
kernel_size: 3
padding: 1
in_channels: 3
out_channels: 1

Conv2d(3, 1, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
output: (1, 1, 8, 8)
two classes -> Conv2d(3, 2, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
```

**How to read it:**
- `Conv2d(3, 1, ...)`: a real PyTorch layer, built from YAML. An 8 x 8 RGB image gives one 8 x 8 output channel, like
  your road model's `(1, 1, 416, 416)`.
- With `+data.classes.building=[8]` the **same** files built `Conv2d(3, 2, ...)`: lesson 2's `${len:...}` gave 2,
  and `instantiate` passed it on. Nothing in the Python code changed.

**Same thing in your code:** `src/model_factory.py:13`:

```python
model = instantiate(cfg.model, _convert_="all")
```

with `conf/architecture/unet.yaml` providing `_target_: segmentation_models_pytorch.create_model`, `arch: Unet`,
`decoder_channels`, the encoder file `encoder_name`, `encoder_weights`, and `config.yaml` `in_channels`, `classes`. So
`architecture=segformer` builds a SegFormer with no code change. `_convert_="all"` makes `instantiate` pass plain Python lists and
dicts (lesson 4's `to_container`) instead of `ListConfig` / `DictConfig`, so the library receives ordinary Python
types (the comment on that line says the same).

**Why `_target_` and not an `if arch == "unet": ... elif ...` in code?** Adding an architecture becomes adding one
YAML file. Your `architecture/` folder has four (unet, fpn, deeplabv3plus, segformer) and `model_factory.py` is still
one line.

**Check your understanding.** *What would `instantiate` do if `arch/conv.yaml` also had `name: conv`?*
Answer: call `torch.nn.Conv2d(..., name="conv")`, which fails: `Conv2d` has no `name` argument. **Every** key in the
block except `_target_` (and other `_..._` keys) becomes an argument. That is why your `model:` block holds only
`create_model` arguments, and things like `pretrain.source` live in their own block.

**Break it:** set `_target_: torch.nn.Conv3d` and predict what the forward pass with a 4-D input says.

---

## Lesson 10: every Hydra and OmegaConf call in your own code

### The script: `docs/learn_hydra/lesson_10_map.py`

It reads every `.py` file under `src/`, skips comments and docstrings, and names the lesson of each call. Run:
`.venv/bin/python docs/learn_hydra/lesson_10_map.py | sort -s -k2,2n`

### Output *(run here: 39 lines)*

```
lesson 1  src/data/make_test_set.py:61           make a config object           classes = OmegaConf.to_container(OmegaConf.load(ROOT / "conf
lesson 1  src/export_onnx.py:34                  make a config object           return OmegaConf.create(json.loads(Path(a.metadata).read_tex
lesson 1  src/export_onnx.py:177                 make a config object           cfg = OmegaConf.create(OmegaConf.to_container(
lesson 1  src/export_onnx.py:199                 make a config object           cfg = OmegaConf.create(OmegaConf.to_container(load_cfg(a), r
lesson 1  src/orchestration/hpo.py:121           make a config object           (run_clearml_optimizer if a.mode == "clearml" else run_manua
lesson 1  src/orchestration/pipeline.py:95       make a config object           cfg = OmegaConf.load(a.config)
lesson 2  src/__init__.py:4                      custom ${...} resolver         OmegaConf.register_new_resolver("len", lambda x: len(x) if x
lesson 3  src/orchestration/pipeline.py:101      merge / struct                 cfg[key] = OmegaConf.merge(cfg[key], dict(kv.split("=", 1) f
lesson 4  src/common/clearml_utils.py:138        get values out                 state = {k: _fmt(choices[k] if k in choices else OmegaConf.s
lesson 4  src/common/clearml_utils.py:139        get values out                 if k in choices or not OmegaConf.is_config(OmegaConf.select(
lesson 4  src/common/clearml_utils.py:148        get values out                 task.connect_configuration(OmegaConf.to_container(cfg, resol
lesson 4  src/common/clearml_utils.py:151        get values out                 Reporter(task).params("Resolved", {k: v for k, v in flatten(
lesson 4  src/training/metadata.py:64            get values out                 "config": OmegaConf.to_container(cfg, resolve=True),
lesson 4  src/training/train.py:67               get values out                 OmegaConf.save(cfg, folder / "config.yaml", resolve=True)
lesson 4  src/training/train.py:117              get values out                 OmegaConf.save(cfg, out_dir / "resolved_config.yaml", resolv
lesson 5  src/common/clearml_utils.py:116        the Hydra app                  c, hc = cfg.clearml, HydraConfig.get()
lesson 5  src/gates/domain_check.py:21           the Hydra app                  @hydra.main(config_path="../../conf", config_name="config",
lesson 5  src/gates/domain_check.py:25           the Hydra app                  gate_production(cfg, task, Reporter(task), resolve_root(cfg)
lesson 5  src/gates/label_check.py:20            the Hydra app                  @hydra.main(config_path="../../conf", config_name="config",
lesson 5  src/gates/label_check.py:25            the Hydra app                  gate_preflight(cfg, task, Reporter(task), resolve_root(cfg),
lesson 5  src/gates/leakage_check.py:56          the Hydra app                  @hydra.main(config_path="../../conf", config_name="config",
lesson 5  src/gates/leakage_check.py:60          the Hydra app                  gate_leakage(cfg, task, Reporter(task), Path(HydraConfig.get
lesson 5  src/gates/serve_gate.py:79             the Hydra app                  @hydra.main(config_path="../../conf", config_name="config",
lesson 5  src/gates/serve_gate.py:83             the Hydra app                  out_dir = Path(HydraConfig.get().runtime.output_dir)
lesson 5  src/training/metadata.py:65            the Hydra app                  "hydra_overrides": list(HydraConfig.get().overrides.task),
lesson 5  src/training/train.py:110              the Hydra app                  @hydra.main(config_path="../../conf", config_name="config",
lesson 5  src/training/train.py:112              the Hydra app                  out_dir = Path(HydraConfig.get().runtime.output_dir)
lesson 5  src/training/train.py:125              the Hydra app                  offline.check_provenance(offline.config_dirs(HydraConfig.get
lesson 8  src/common/clearml_utils.py:105        compose without the decorator  def recompose(hc: HydraConfig, tunables: dict[str, Any]) ->
lesson 8  src/common/clearml_utils.py:108        compose without the decorator  return hydra.compose(config_name=hc.job.config_name,
lesson 8  src/common/clearml_utils.py:145        compose without the decorator  cfg = recompose(hc, changed)
lesson 8  src/export_onnx.py:40                  compose without the decorator  from hydra import compose, initialize_config_dir
lesson 8  src/export_onnx.py:44                  compose without the decorator  return compose("config", overrides=overrides)
lesson 8  src/export_onnx.py:45                  compose without the decorator  with initialize_config_dir(config_dir=str(Path(__file__).res
lesson 8  src/export_onnx.py:46                  compose without the decorator  return compose("config", overrides=overrides)
lesson 8  src/gates/production_shift.py:114      compose without the decorator  from hydra import compose, initialize_config_dir
lesson 8  src/gates/production_shift.py:116      compose without the decorator  with initialize_config_dir(config_dir=str(Path(__file__).res
lesson 8  src/gates/production_shift.py:117      compose without the decorator  cfg = compose("config", overrides=[f"data={data}", "clearml.
lesson 9  src/model_factory.py:13                _target_ -> object             model = instantiate(cfg.model, _convert_="all")
```

**How to read it:** 39 calls, and every one is a lesson you have run. Lessons 6 and 7 do not appear because they are
**YAML and command line**, not Python: they are in `conf/` (groups, defaults lists, `@package`) and in every command
you type. The `hpo.py:121` line is a lesson 1 call (`OmegaConf.load(a.space)`, the HPO search space) at the end of a
long line.

### Your `train.py`, top to bottom, in lesson numbers

| Line(s) | What happens | Lesson |
|---|---|---|
| `src/__init__.py:4` (on import) | register the `len` resolver | 2 |
| `train.py:110` | `@hydra.main(config_path="../../conf")`: groups and defaults merged, your command line applied, struct on | 5, 6, 7, 3 |
| `train.py:112` | the output folder from `HydraConfig.get()` | 5 |
| `train.py:114` → `clearml_utils.py:135-145` | read `choices`, `select` / `is_config` the tunable keys, and `recompose` with what ClearML changed | 5, 4, 8 |
| `train.py:117` | `OmegaConf.save(..., resolve=True)`: `resolved_config.yaml` | 4 |
| `train.py:126` → `67` | `run_config/config.yaml`, the config that really ran | 4 |
| `train.py:136` → `model_factory.py:13` | `instantiate(cfg.model)`: the Unet | 9 |
| everywhere | `cfg.train.batch_size`, `cfg.data.classes`, ... with `${...}` worked out when read | 1, 2 |

**Check your understanding.** *A pipeline step runs `train.py` with no arguments, and its ClearML Overrides say
`data=oem_road`. Name the lesson behind each of the three things that happen to `cfg` before training.*
Answer: (1) `@hydra.main` builds the default config, `data=loveda` (lessons 5-6); (2) `init_clearml` sees `data`
changed and `recompose`s with `data=oem_road` (lesson 8); (3) `oem_road.yaml` pulls in `_oem_base.yaml` through its
own defaults list (lesson 6), and `model.classes` becomes 1 through `${len:...}` (lesson 2).

---

## What to read next

1. `CONFIG_TO_TRAIN.md`: your real `conf/config.yaml` into `train.py`; it should now read as lessons 1-9 on the real
   files.
2. `CLEARML_STEP_BY_STEP.md` lesson 3: the ClearML side of `recompose`.
3. `PIPELINE_START_TO_END.md` Stages C and E: both libraries in the full pipeline.

## What these lessons left behind

| Where | What |
|---|---|
| `docs/learn_hydra/` | the scripts and the practice `conf/` |
| `outputs/2026-11-23/22-42-24/` | the one output folder lesson 5 made (`outputs/` is in `.gitignore`; delete it whenever) |

Nothing was sent to ClearML.

## Summarise it yourself

Without looking: write the order in which these happen for `python lesson_5_app.py data=building +preset=quick`:
`_self_` of `config.yaml`, `data/_base`, `data/building`, `preset/quick`, struct mode switched on. Then check with
`--info defaults` and `--cfg job`.
