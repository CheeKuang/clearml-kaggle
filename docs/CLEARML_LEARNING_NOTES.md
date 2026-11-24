# ClearML learning notes: OEM SegFormer vs Unet

# 0. The big picture first

> **About the screenshots.** They come from ClearML's public documentation (clear.ml/docs, pages *Tracking Tasks* and *Comparing Tasks*), not from this project. They show the same screens your run will have, with someone else's example data (a chatbot, a YOLO model, a CIFAR classifier). Everything else (file names, line numbers, numbers) comes from this repository's code. Sources for the ideas: ClearML documentation, Hydra documentation, PyTorch Lightning documentation.

**Running example for every section.** One run: the OEM **building** model, `Segformer-mit_b0`, composed as `data=oem_building architecture=segformer encoder=mit_b0_imagenet loss=building`, with `optimizer.lr=1e-4` and `train.epochs=30`. The comparison run is the same with `architecture=unet encoder=resnet34_imagenet`.

```text
 your laptop                       ClearML server                    agent machine (Kaggle GPU)
 ───────────                       ──────────────                    ──────────────────────────
 python -m src.training.train ──►  Task #1  "Segformer-mit_b0"       (waits on queue "kaggle")
   Hydra builds cfg                 = BASE TASK (code commit,
   Task.init records it              Overrides, packages, ...)
                                        │  you click CLONE in the web UI
                                        ▼
                                    Task #2 (draft)  ◄── you edit Overrides
                                        │  you click ENQUEUE → queue "kaggle"
                                        ▼
                                    Task #2 (queued) ─────────────►  agent pulls it, checks out the
                                                                      commit, installs packages, runs
                                                                      train.py; Task.init(...) now
                                                                      returns the EDITED values
                                    Task #2 (completed) ◄──────────  scalars, artifacts, model upload
```

**Words used below, one sentence each:**
- **Task:** one ClearML record of one run: code version, settings, results.
- **Base task:** a Task you run once only to have a template to copy.
- **Clone:** a draft copy of a Task whose settings you can edit.
- **Enqueue:** put a draft Task into a queue so a machine will run it.
- **Queue:** a named waiting line on the ClearML server (yours: `kaggle`).
- **Agent:** a program on a GPU machine that takes Tasks from a queue and runs them (`kaggle/start_agent.py`).
- **Overrides:** your own settings section in the Task (`Hyperparameters → Overrides`) holding the keys you allowed to be edited.
- **Scalar:** one number per epoch (or step) that ClearML plots as a curve.
- **Epoch:** one full pass over the training tiles.

**In layman's terms:** ClearML is a lab notebook plus a job scheduler. The notebook (Task) remembers exactly what was run. The scheduler (queue + agent) lets you say "run that again, but with this one setting changed" without touching code.

---

# 1. How your app works with ClearML

## 1.1 Order: Hydra first, ClearML second

**Mechanism.** `@hydra.main` reads `conf/`, applies command-line overrides, creates the output folder, and only then calls `main(cfg)`. ClearML starts inside `main`.

```python
# src/training/train.py:288-294   (runs in this order, top to bottom)
@hydra.main(config_path="../../conf", config_name="config", version_base="1.3")   # 1. Hydra builds cfg
def main(cfg: DictConfig):
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    task, cfg = init_clearml(cfg)                                                   # 2. ClearML records it
```
```python
# src/common/clearml_utils.py:172-174   (inside init_clearml, in _start_task)
task = Task.init(project_name=c.project, task_name=c.task_name, task_type=Task.TaskTypes.training, ...
                 auto_connect_frameworks={"hydra": False})   # ClearML's own Hydra hook is switched OFF
```

**Running example:** Hydra composes the building config, so `c.task_name` becomes `Segformer-mit_b0`, and `Task.init` creates a Task with that name.

**In layman's terms:** Hydra finishes the recipe card, then ClearML photographs it and files it. The photo is taken after the recipe is final.

**Check your understanding.** If `Task.init` ran *before* Hydra, what would the Task name be? *Answer:* It could not be `Segformer-mit_b0`, because the name is built from the composed config, which does not exist yet.

## 1.2 What the Task records

**Mechanism.** At `Task.init`, ClearML looks at your git folder and Python environment. Your code then adds the Hydra config in extra sections.

| ClearML tab | What | Set by | Where |
|---|---|---|---|
| Execution | repo, commit, diff of tracked files, packages | ClearML automatically (+ forced packages) | `clearml_utils.py:159-165` |
| Hyperparameters → **Overrides** | editable keys, as text | `task.connect(current, name="Overrides")` | `clearml_utils.py:197` |
| Hyperparameters → **Resolved/…** | every final value (display only) | `Reporter.params` | `clearml_utils.py:212` |
| Hyperparameters → **Run/…** | tile counts, data hashes, device, scheduler | `reporter.params("Run", run)` | `train.py:319` |
| Configuration → **resolved_config** | the final config as one blob | `connect_configuration` | `clearml_utils.py:210` |

**Running example:** the `Segformer-mit_b0` Task has `Overrides/architecture = segformer`, `Overrides/optimizer.lr = 1e-4`, and a `Run/scheduler = CosineAnnealingLR(T_max=30)` row.

### Execution: repository and commit
![Execution tab, source code section (ClearML docs example)](images/clearml_ss/webapp_exp_source_code.png)

*What to expect:* a **Commit ID** and **Script path**. The agent checks out exactly this commit.

### Execution: uncommitted changes (the diff)
![Uncommitted changes section (ClearML docs example)](images/clearml_ss/webapp_exp_uncommitted_changes.png)

*What to expect:* `diff --git` text for **tracked** files only. Your working tree has untracked files (`src/gates/label_check.py`, `conf/data/oem_vegetation_tree.yaml`, `conf/encoder/resnet50_imagenet.yaml`), so they would not exist on an agent. Commit and push first.

### Execution: installed packages
![Python packages section (ClearML docs example)](images/clearml_ss/webapp_exp_installed_packages.png)

*What to expect:* pinned versions. The agent installs exactly these. Your forced list (`lightning`, `hydra-core`, `onnx<1.19`, `protobuf<6`) is added before `Task.init`.

### Hyperparameters tab
![Hyperparameters sections (ClearML docs example: section "Args")](images/clearml_ss/webapp_tracking_22.png)

*What to expect:* a left list of **sections**. The example has `Args`; yours has **Overrides**, **Resolved**, **Run**. There is no `Hydra` section, because of `{"hydra": False}`.

### Configuration tab
![Configuration object (ClearML docs example)](images/clearml_ss/webapp_tracking_24.png)

*What to expect:* a text blob. Your equivalent is `resolved_config`.

**In layman's terms:** the Task is a receipt for a run: which code, which packages, which settings.

**Check your understanding.** Why would the building Task fail on an agent if `label_check.py` is untracked? *Answer:* ClearML saves the commit plus the diff of tracked files only, so an untracked file is not on the agent.

## 1.3 Clone → edit → Enqueue: what is editable

**Mechanism.** On the agent, `task.connect(current, name="Overrides")` returns the values stored on the clone, not the ones in your files. Values that differ from the base task are fed back to Hydra (`recompose`, `clearml_utils.py:139`), so Hydra rebuilds `cfg` with your edits.

**Two ways to edit, and which you have.** ClearML's own Hydra binding offers (1) `Hyperparameters → Hydra` dot-notation overrides, or (2) editing the `OmegaConf` blob after setting `_allow_omegaconf_edit_` to True. `_allow_omegaconf_edit_` appears **nowhere** in your code, and your `{"hydra": False}` switches that binding off, so **neither exists in your Tasks**. You use your own **Overrides** section instead, driven by the `clearml.tunable` list in `conf/config.yaml`.

**Running example: switching segformer → unet.** There is no `model` group, so change two keys together, because a `mit_b0` encoder does not fit a Unet:

```text
Hyperparameters → Overrides (on the clone)
  architecture : segformer        →  unet
  encoder      : mit_b0_imagenet  →  resnet34_imagenet
  optimizer.lr : 1e-4             →  3e-4
```

**Where each kind of value lives (is it fixed?):**

| Kind | Examples | Editable in the UI? | Where |
|---|---|---|---|
| **Config, tunable** | `architecture`, `encoder`, `optimizer.lr`, `train.epochs`, `augment.*`, `data.clearml_dataset_id` | yes | `config.yaml`, `clearml.tunable` list |
| **Config, NOT tunable** | `train.patience`, `train.amp`, `num_workers`, `seed`, `optimizer.name`, `loss.pos_weight`, `sweep.*`, `export.*` | no | `config.yaml` |
| **Hardcoded in code** | scheduler `CosineAnnealingLR` | no | `module.py:179` |
| | validation threshold 0.5 | no | `module.py:29` (`VAL_THRESHOLD`) |
| | early-stop / checkpoint monitor `val/iou` | no | `train.py:183,185` |
| | `devices=1`, `num_sanity_val_steps=0`, `shuffle`, `drop_last` | no | `train.py:186,173,190` |
| **From the data** | tile counts, data hashes | n/a (display only) | `Run/…` |

To make a non-tunable key editable: add it to `clearml.tunable`, then re-register the base task.

**What the agent machine needs:**
- Queue `kaggle`, served by an agent (`kaggle/start_agent.py`); the pipeline controller uses `services`.
- Internet On (smp downloads `mit_b0` weights; pip installs packages). `offline/Dockerfile` is the offline option and is marked UNTESTED.
- Data through `data.clearml_dataset_id`, because `./data/oem_416` does not exist on the agent.
- Code committed and pushed; private repos need `GIT_USER` and `GIT_TOKEN`.

**In layman's terms:** the clone is a photocopy of the recipe card with a few blanks you are allowed to rewrite. Anything not in the list of blanks stays as printed.

**Check your understanding.** You want to raise `train.patience` from 8 to 12 on a clone. Does the Overrides edit work? *Answer:* No. `train.patience` is not in `clearml.tunable`, so the agent ignores it.

## 1.4 Moving to another ClearML server

**Mechanism.** A Task is a database row on one server. Moving means either rebuilding it from git (a), or copying its definition as a dictionary (b). Checked on clearml 2.1.12: `Task.export_task() -> dict` and `Task.import_task(task_data, target_task=None, update=False)`.

| | (a) Re-run from git, `clearml.conf` points at server B | (b) `export_task` / `import_task` |
|---|---|---|
| What it does | creates a **new** Task on B by running the code | copies the Task **definition** |
| Code change | none | none in the app; a small separate script (two processes, one per server) |
| Needs | pushed commit, B credentials, an agent on B | reachable git repo, compatible B API version |

**Does not transfer in either case:** the Task ID, scalars and plots, artifacts, model weights, datasets (`data.clearml_dataset_id` is server-specific, so re-upload with `src.data.upload`), `init_from`/`resume_from` URLs that point at server A, and the base tasks the pipeline finds by name (`newest_base_task_id`). I did not test either path on two servers.

**In layman's terms:** (a) is re-cooking the dish in a new kitchen. (b) is photocopying the recipe card; neither moves the finished food.

**Check your understanding.** After `import_task` on B, can the agent on B run it if `data.clearml_dataset_id` still has A's id? *Answer:* No, the dataset id does not exist on B.

---

# 2. Scalars: troubleshooting and improving training

## 2.1 What is logged

**Mechanism.** Nothing is auto-captured from TensorBoard. Lightning's `self.log` goes through your `ClearMLLogger`, which calls `report_scalar(title, series, value, epoch)`. The key `val/iou` is split at the slash into title `val`, series `iou`.

```python
# src/training/logger.py:38-47   (called by Lightning at the end of each epoch)
def log_metrics(self, metrics, step=None):
    it = int(metrics.get("epoch", step or 0))
    for key, value in metrics.items():
        title, _, series = key.partition("/")
        self._log.report_scalar(title if series else "metrics", series or key, float(value), it)
```

| Scalar | Logged at | Notes |
|---|---|---|
| `train/loss`, `val/loss` | `module.py:107`, `:143` | epoch mean |
| `train/lr` | `module.py:108` | decoder group only (`param_groups[0]`) |
| `val/iou`, `f1`, `precision`, `recall` | `module.py:150-155` | mean over classes |
| `val/iou_<class>` etc. | `module.py:152-154` | only when there are several classes |
| `sweep/*`, `best_val_iou`, ONNX IoUs | `sweep.py:71-85`, `train.py:330` | after training |
| GPU / CPU / memory | none | ClearML automatic (`:monitor:gpu`) |

**Running example:** for the single-class `Segformer-mit_b0` building model, `val/iou_<class>` is not logged, because the mean over one class is that class.

**Missing:** train IoU, per-step loss, gradient norm. (The encoder learning rate was missing too; it is now added, below.)

**Added (applied, `src/training/module.py:109`).** In `training_step`, right after the `train/lr` line:
```python
self.log("train/lr_encoder", self.optimizers().param_groups[1]["lr"], on_step=False, on_epoch=True)
```

![Scalars tab: group by metric, plus the :monitor:gpu entry in the left list (ClearML docs example)](images/clearml_ss/webapp_tracking_33.png)

*What to expect:* a plot per **title**, series as coloured lines, and a **Find scalars** list that includes `:monitor:gpu`. In your task the `val` plot holds `iou`, `loss`, `f1`, ... together, so hide the series you do not need.

![Scalars tab: single-value summary (ClearML docs example)](images/clearml_ss/webapp_single_scalar_plot.png)

*What to expect:* a **Summary** table. Yours would show `best_val_iou`, `sweep_best_*` and the ONNX IoUs.

**In layman's terms:** scalars are the dashboard gauges of training: one reading per epoch.

**Check your understanding.** Why use `self.log` for the new line and not a direct `report_scalar`? *Answer:* `self.log` already ends in `report_scalar` via `ClearMLLogger`, with epoch averaging; a direct call would bypass that and could duplicate the route.

## 2.2 Reading the curves, and the config key to change

**Mechanism.** Every symptom is a different relationship between the train curve, the val curve and the learning-rate curve. The fix is the key that moves that relationship.

**Cosine caveat (running example).** `CosineAnnealingLR(T_max=30)` with lr 1e-4 gives, at epoch e, `0.5 · 1e-4 · (1 + cos(π·e/30))`: **1e-4** at epoch 0, **9.3e-5** at epoch 5, **7.5e-5** at epoch 10, **5e-5** at epoch 15, **2.7e-7** at epoch 29 (computed). So curves flatten at the end partly because the learning rate reaches zero, not only because the model converged.

| Symptom (in `Segformer-mit_b0`) | Meaning | Key to change (Overrides unless noted) | In layman's terms |
|---|---|---|---|
| `train/loss` falls, `val/loss` rises or `val/iou` peaks then falls | overfitting | `augment.hflip/vflip` up, `optimizer.weight_decay` up, `train.epochs` down, `train.freeze_encoder=true` + `optimizer.encoder_lr_mult=0.1` | memorising the practice questions |
| both still falling, `val/iou` still rising | unfinished | `train.epochs` up, or `train.resume_from=<ckpt>` | stopped studying too early |
| both flat and high | underfitting | `optimizer.lr` up, `train.freeze_encoder=false`, `encoder=mit_b1_imagenet`, `loss.dice_weight` / `loss.pos_weight`; run `label_check` | not studying hard enough, or wrong textbook |
| spikes or NaN | unstable | `optimizer.lr` down (1e-4 → 5e-5), `train.batch_size` up | steps too big |
| one class low in `val/iou_<class>` | weak class (multi-class only) | `loss=<class>` group, `loss.pos_weight`, `architecture` (SegFormer predicts at 1/4 resolution, which hurts thin roads) | one subject failing |
| `train/lr` flat at 1e-4 | scheduler not stepping | code: `module.py:179` (not editable in the UI) | the dimmer stuck on |
| Monitor: GPU utilisation low, CPU busy | data-loading bottleneck | `train.batch_size` up; `train.num_workers` (config.yaml: 4) is **not** tunable | the chef waits for ingredients |

`train.patience` and `train.amp` are not tunable either.

**Check your understanding.** `train/lr` is a flat line at 1e-4 for all 30 epochs. Which key do you change in the clone? *Answer:* None. It is hardcoded in `module.py:179`; you must change code.

## 2.3 Worked example (hand-checkable)

**These thresholds are rules of thumb, not a standard.** Running example: validation `val/iou` (mean IoU) of `Segformer-mit_b0` over a short 10-epoch run. The numbers are **made up** to be checkable by hand.

**Steps from raw input to a verdict:**
1. Write the 10 `val/iou` values, epochs 0 to 9.
2. `best` = the largest value. `final` = the epoch-9 value.
3. `drop = best − final`. **Overfit** if `drop > 0.02`.
4. `gain = v[9] − v[4]` (the last 5 epochs). **Still improving** if `gain > 0.01`.

| Case | val/iou, epochs 0-9 | best | final | drop | gain | Overfit? | Still improving? |
|---|---|---|---|---|---|---|---|
| A pass | .30 .38 .43 .46 .48 .50 .52 .53 .54 .55 | .55 | .55 | 0.00 | .55 − .48 = +0.07 | no | **yes** |
| B fail | .30 .40 .47 .52 .55 .57 .56 .55 .54 .53 | .57 | .53 | **0.04** | .53 − .55 = −0.02 | **yes** | no |
| C edge | .30 .40 .47 .52 .55 .55 .54 .54 .53 .53 | .55 | .53 | **0.02 exactly** | −0.02 | **no** (not > 0.02) | no |
| D edge | .30 .40 .47 .52 .55 .55 .55 .555 .555 .56 | .56 | .56 | 0.00 | .56 − .55 = **0.01 exactly** | no | **no** (not > 0.01) |

**Python float trap (verified by running it):** `0.55 − 0.53` is `0.020000000000000018`, so a raw `> 0.02` wrongly flags case C as overfit, and `0.56 − 0.55 > 0.01` is wrongly `True` for case D. Round to 4 digits first.

Notes: with early stopping, "final" is the epoch where training stopped; `best.ckpt` keeps the best epoch, so overfitting is what that checkpoint already saved you from. Case A says "train longer" (`train.epochs` up or `train.resume_from`); case B says "regularise" (the overfit row of 2.2).

![Compare Tasks: Details view, differing fields highlighted (ClearML docs example)](images/clearml_ss/webapp_compare_05.png)

*What to expect:* red rows are the fields that differ between tasks. For your SegFormer and Unet runs, only `architecture`, `encoder` and `optimizer.lr` should be red in the Overrides.

**In layman's terms:** the rule asks "did the best exam score fall by more than two points by the end?", and "did the score still rise over the last five exams?".

**Check your understanding.** A run has best 0.60, final 0.575. Overfit by the rule? *Answer:* drop = 0.025 > 0.02, so yes.

---

# 3. Ten-minute hands-on exercise

Each step says what to **expect before you do it**, then what to compare.

1. **Minutes 0-2: look.** Open the `Segformer-mit_b0` base task. Read *Execution*, *Hyperparameters* (Overrides, Resolved, Run), *Configuration → resolved_config*. *Expect:* no `Hydra` section; a commit id; `Run/scheduler = CosineAnnealingLR(T_max=30)`.
2. **Minutes 2-5: correct clone.** Clone it. In Overrides set `train.epochs=2`, `architecture=unet`, `encoder=resnet34_imagenet`, `optimizer.lr=3e-4`. Enqueue to `kaggle`. *Expect:* the agent log prints `[clearml] config recomposed with remote overrides: {...}`; `Resolved/architecture = unet`.
3. **Minutes 5-8: deliberate mistake.** Clone again, leave Overrides alone. In *Configuration → resolved_config* change `lr` to `0.01`, save, enqueue. *Expect:* no recompose line, and `train/lr` starts at the original 1e-4, not 0.01. The edit silently does nothing because of `ignore_remote_overrides=True` (`clearml_utils.py:211`). I have not verified whether the blob itself is overwritten, so judge by `train/lr`.
4. **Minutes 8-10: read the curves.** Open Scalars for both runs, use Compare, and apply section 2.3 by hand.

Without a running agent, steps 2-3 stay "Pending". Use your Kaggle agent or a local `clearml-agent daemon --queue <q> --foreground`.

**Now say it back.** In two sentences, explain in your own words why step 3's edit did nothing. I will correct any gap.
