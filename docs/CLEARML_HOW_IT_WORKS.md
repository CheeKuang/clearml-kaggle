# How this project runs on ClearML: from one run to the gated pipeline

*Nov 18, 2026. Written from the code on branch `refactor/layout`. I read the code; I did not run it for this guide. Every command in "Try it" tells you what to expect, so you can check me.*

## 0. How to read this guide

Each part has the same shape: **mechanism** (what happens behind the call), then **code** (small labeled blocks, always with the file and the place in it), then **what you should see**, then one **check your understanding** question.

Do the "Try it" boxes. They take minutes, and a prediction you then compare is worth more than a page of reading.

| Part | Question it answers |
|---|---|
| 1 | Who talks to whom? (the big picture) |
| 2 | What do the words mean? |
| 3 | What does one training run do with ClearML? |
| 4 | Where does the data live, and how does a run get it? |
| 5 | What is a base task, and how does a clone get its settings? |
| 6 | How does a GPU machine become an agent? |
| 7 | How does the pipeline build its steps? |
| 8 | How do the gates stop a bad run early? |
| 9 | What happens inside one `train_<class>` step, and what does it leave behind? |
| 10 | Resume, init-from, HPO: the extras |
| 11 | Where this project differs from a textbook ClearML example |
| 12 | Hands-on checklist, when something fails, say it back |
| 13 | Where to look in the web UI after a run |

---

## 1. The big picture

**Mechanism.** ClearML never trains anything. Your laptop and the GPU machine (the *agent*) only ever talk to the **ClearML server**. Your **code** travels separately, through **git**. The server stores *which commit to run and with which settings*, never the code itself.

```
 YOUR LAPTOP                    CLEARML SERVER (app.clear.ml)            GPU MACHINE (Kaggle notebook)
 -----------                    -----------------------------            -----------------------------
 python -m src.orchestration    API server + queues                      clearml-agent daemon
   .pipeline                      tasks, parameters, metrics               polls queue "kaggle"
 Task.init(...)  ------------>  file server                              clones the repo at the commit
   records the recipe             datasets, models, artifacts              builds a fresh venv
 git push --------+                                                      runs  python -m src.training.train
                  |             web UI  <---- you watch here  <------     sends metrics, ONNX files back
                  v
              GitHub repo   -------------------- git clone ------------>
              (code only, by commit)
```

The order things happen in, for one remote run:

1. On the laptop, `Task.init` records the recipe on the server: repo, commit, entry command, packages, parameters.
2. You `git push`. The server stores only the commit id.
3. The task is put in a **queue** (here: `kaggle`).
4. The **agent** asks the server "anything for me?" every few seconds, and receives the task.
5. The agent clones the commit from GitHub, builds a fresh virtualenv, installs the recorded packages, and runs the entry command with the task's parameters.
6. Your script uses the GPU. Metrics, images, ONNX files and the checkpoint flow back to the server. You see them in the web UI.

**Check your understanding.** The agent is on Kaggle and your edited `train.py` is only on your laptop. Does the agent see the edit?
*Answer: no. The agent gets code only from git, at the recorded commit. Uncommitted edits to tracked files are saved as a diff by ClearML, but a brand-new untracked file is not, which is why `init_clearml` prints a warning about untracked files under `src/` and `conf/` (Part 3).*

---

## 2. Words you will meet

Every term below is used later without a new explanation.

| Word | Plain meaning | Where you meet it here |
|---|---|---|
| **Task** | One recorded run: code version, parameters, environment, results. Also the recipe an agent can re-run. | Experiments list in the web UI |
| **Queue** | A named inbox of tasks waiting for an agent. An agent reads only the queue it was told to watch. | `kaggle`, `services` |
| **Enqueue** | Put a task in a queue. You enqueue the task, never the agent. | the pipeline does it for every step |
| **Agent** | A program on the GPU machine that fetches code, builds an environment and runs your script. | `kaggle/start_agent.py` |
| **Daemon** | A program that keeps running in the background, waiting for work, instead of doing one job and exiting. | `clearml-agent daemon` |
| **Virtualenv** | A clean folder of Python packages for one task. Nothing to do with the GPU. | built by the agent per task |
| **Commit** | A saved snapshot of your code in git. The task stores this id, not "latest". | Execution tab |
| **Clone** | A copy of a task whose parameters you may edit before it runs. (git also says "clone" for fetching a repo: a different thing.) | every pipeline step |
| **Base task** | A template task you register once. Every real run is a clone of it. | `domain-check`, `serve-gate`, `Unet-resnet34` |
| **Artifact** | A file or object attached to a task. | `onnx`, `onnx_shrunk`, `metadata` |
| **Hydra** | The library that holds *all* settings as YAML files in `conf/` and lets you override any of them as `key=value`. | `conf/`, `@hydra.main` |
| **Override** | A value that replaces a default. From the command line (Hydra) or from ClearML. | `train.epochs=2` |
| **Config group** | A folder in `conf/` where you pick one file by name. | `architecture=unet`, `data=oem_road` |
| **`_target_`** | A Hydra key that names the Python function or class to build; the other keys become its arguments. | `conf/architecture/segformer.yaml` |
| **Pipeline** | Tasks chained so one starts after another finishes. A small **controller** task creates and watches them. | `src/orchestration/pipeline.py` |
| **Gate** | A check that stops the pipeline when something looks wrong. | exit code 2 |
| **Info file** | A small file next to a model (`<class>.onnx.json`) holding its threshold and provenance. | export |

---

## 3. One training run and ClearML

### 3.1 Mechanism

`python -m src.training.train` is a normal Hydra program. Its first line of real work is `init_clearml(cfg)`, which turns it into a ClearML task and decides *which settings can be changed from outside*.

The design rule: **Hydra is the only config authority.** ClearML never edits the YAML files. It only *supplies override values*, and only for the keys listed in `clearml.tunable`.

### 3.2 The one list that controls what is editable

**File:** `conf/config.yaml`, block `clearml:`. It runs first, because it is configuration.

```yaml
clearml:
  enabled: true                 # false = fully offline, no Task is created
  project: chisel-segmentation
  task_name: ${model.arch}-${model.encoder_name}
  execute_remotely: false       # see 3.4
  queue: kaggle
  tunable:                      # ONLY these keys can be changed from ClearML
    - architecture
    - encoder
    - loss
    - data
    - optimizer.lr
    - train.epochs
    - train.batch_size
    - train.resume_from
    # ... also: weight_decay, loss weights, init_from, freeze_*, augment.*,
    #     data.root, data.clearml_dataset_id, preflight.*, serve.*
```

`architecture`, `encoder`, `loss` and `data` are **config groups**: changing one swaps a whole YAML file (`architecture=segformer` loads `conf/architecture/segformer.yaml`).

To make a new setting editable from the UI, a pipeline or HPO: add its key to this list. Nothing else.

### 3.3 What `init_clearml` does, in order

**File:** `src/common/clearml_utils.py`, function `init_clearml`. Called at the top of `main()` in `src/training/train.py`, before data or model exist.

```python
# 1. warn about files git does not know (the agent will not have them)
if untracked := git_state()["untracked"]: print("[clearml] WARNING ...")

# 2. tell ClearML the packages it cannot find by reading imports
for pkg in FORCED_REQUIREMENTS: Task.add_requirements(pkg)
Task.add_requirements("onnx", "<1.19"); Task.add_requirements("protobuf", "<6")

# 3. create the task on the server
task = Task.init(project_name=c.project, task_name=c.task_name,
                 task_type=Task.TaskTypes.training, reuse_last_task_id=False,
                 output_uri=c.output_uri, auto_connect_frameworks={"hydra": False})
```

Why each step exists:

1. **The untracked warning.** The agent only has what is in git. ClearML records the commit and the diff of *tracked* files; a new module you never `git add`ed does not exist on the agent.
2. **Forced requirements.** Hydra imports classes from `_target_` strings *inside functions*, so ClearML's static scan of imports misses them. They are listed by hand. The `onnx<1.19` / `protobuf<6` pins avoid a clash with Kaggle's preinstalled protobuf 5 (the comment in the code explains it).
3. **`Task.init`.** This sends the recipe to the API server. `auto_connect_frameworks={"hydra": False}` switches off ClearML's own Hydra integration, so there is only one authority.

Next, the part that makes remote editing work:

```python
choices = hc.runtime.choices        # the option NAME a config group chose, e.g. loss -> "road"
state = {k: _fmt(choices[k] if k in choices else OmegaConf.select(cfg, k)) for k in c.tunable}
original = dict(state)
tunables = {k: _fmt(v) for k, v in task.connect(state, name="Overrides").items()}
if changed := {k: v for k, v in tunables.items() if v != original.get(k)}:
    cfg = recompose(hc, changed)
```

Read it as three moves:

1. Build a flat dict `{"optimizer.lr": "0.0003", "loss": "default", ...}` with one entry per tunable key. Every value is text.
2. `task.connect(state, name="Overrides")` shows that dict in the UI under **Configuration → Hyperparameters → Overrides**. On your laptop it returns your values. **On an agent running a clone, it returns the values that were edited on the clone.**
3. Keep only the keys whose value *differs* from the original, and rebuild the Hydra config with those overrides (`recompose`).

**Why "only the changed ones"?** A clone carries the base task's value of *every* tunable key. Suppose the base task was registered with `loss=default` (`bce_weight: 0.5`), and a clone sets only `loss=road`. If the code re-applied every key, `loss.bce_weight=0.5` would overwrite `road.yaml`'s own `0.3`. Applying only what differs keeps road's weights.

**Why text?** `connect()` casts a remote value to the type of the local default. A float like `0.3` over an integer `8` is silently dropped. Connecting everything as text avoids it. `_fmt` maps `None`, `""` and `"None"` to Hydra's `null`.

After that:

```python
task.connect_configuration(OmegaConf.to_container(cfg, resolve=True), name="resolved_config",
                           ignore_remote_overrides=True)       # the FINAL config, for you to read
Reporter(task).params("Resolved", {...})                         # same, one field per value
task.connect_label_enumeration({"background": 0, "road": 1, ...})
if c.execute_remotely: task.execute_remotely(queue_name=c.queue, ...)   # see 3.4
```

`Resolved` is display only. To change a run you edit **Overrides**, never Resolved.

### 3.4 `execute_remotely` here is a config flag, not a line you add

A generic guide has you write `task.execute_remotely(queue_name="default", exit_process=True)` in `main`. In this project that call exists, but it is switched by `clearml.execute_remotely` (default `false`). The normal remote routes are different: the **pipeline** clones base tasks and enqueues the clones (Part 7), and the **UI** lets you clone and enqueue by hand.

### 3.5 Metrics: how the scalars get to ClearML

Lightning logs `train/loss`, `val/iou`, ... **File:** `src/training/logger.py`. `ClearMLLogger.log_metrics` splits a key like `val/iou` at the slash: title `val`, series `iou`, with the **epoch** as the x-axis. The HPO objective in `hpo/space.yaml` reads exactly that pair (`title: val, series: iou`).

As in any ClearML script, `report_scalar` only appends to an in-memory queue; a background thread sends the batches. Training is never slowed by the network.

**What you should see (a local run with ClearML off).** `[val/iou] it=3 0.41234`-style lines printed by `Reporter.scalar`, and no task created.

**Check your understanding.** You edit `Resolved/optimizer.lr` on a clone in the UI and run it. Does the learning rate change?
*Answer: no. Resolved is display only. Edit `Overrides/optimizer.lr`.*

---

## 4. Data

### 4.1 Mechanism

A ClearML **Dataset** is split in two. The file list, hashes and version links (metadata) sit on the API server. The files, zipped in chunks, sit on the file server. A new version stores only what changed if you give it a `--parent`.

A remote agent has none of your local files, so the dataset is fetched **by id**, and the agent trains from its own local copy of it (a DataLoader reads thousands of small files per epoch; that must be local disk).

### 4.2 Upload, once per data version

**File:** `src/data/upload.py`. Run on the laptop.

```bash
python -m src.data.upload --path data/oem_416 --name oem-416
# optional: --parent <previous dataset id>   (stores only the difference)
```

Inside, the ClearML pattern is `Dataset.create` → `add_files` → `upload` → `finalize` (locks the version). It **prints `dataset id: <32 hex>`**. Keep that id.

### 4.3 Use, inside every run

**File:** `src/data/tiles.py`, function `resolve_root`, called from `train.py` before the DataLoaders.

```python
if ds_id := cfg.data.get("clearml_dataset_id"):
    return Path(ClearMLDataset.get(dataset_id=ds_id).get_local_copy())   # downloads once, then cached
return Path(cfg.data.root)                                               # a local folder otherwise
```

The id reaches the agent as an override: `data.clearml_dataset_id` is in `clearml.tunable`, and the pipeline passes it with `--param data.clearml_dataset_id=<id>`. Because it is an Overrides value, **the id is recorded on every task**, so you can tell later exactly which data a run used.

**What you should see.** After upload, the dataset in the web UI under Datasets with a file count. On the agent's first run the log shows the download; on the second run on the same machine, none.

**Check your understanding.** Why pin by id, not by name?
*Answer: a name returns the latest version, so two runs a month apart could silently use different data. An id is one frozen version.*

---

## 5. Base tasks: the templates every remote run copies

### 5.1 Mechanism

An agent or pipeline never re-runs your laptop's process. It **clones a base task**: a task registered once that records the commit, the command and the settings. A clone shares the code and environment of the base, so any difference in results comes from the parameters you changed.

### 5.2 The three base tasks

| Base task name | Registered by running (no arguments) | Used for |
|---|---|---|
| `domain-check` | `python -m src.gates.domain_check` | the data gate |
| `serve-gate` | `python -m src.gates.serve_gate` | both serving gates |
| `Unet-resnet34` | `python -m src.training.train` | every `train_<class>` step |

The names are not accidental. `domain_check.py` and `serve_gate.py` set `cfg.clearml.task_name` to a fixed string ("a stable name: the pipeline finds the base task by it"). The train task is named by the config: `${model.arch}-${model.encoder_name}`, which is why even the SegFormer pipelines clone a base task called `Unet-resnet34` and override `architecture` and `encoder` on the clone.

Registering means: run the script once. ClearML records everything at the start, so the run may be stopped after about 80 seconds (a statement from the older handbook, `docs/GUIDE.md`; I did not verify it).

### 5.3 Rules that cost hours when ignored

1. **Push first.** The agent clones from GitHub. What is not pushed does not exist for it.
2. **A base task is pinned to one commit.** After new code, register again and archive the old one. A clone of the old base runs the old code.
3. **Register with no extra arguments.** `train.py` says so in its docstring: extra arguments are baked into every clone. (The older handbook describes a smoke run with `sweep.enabled=false` that silently disabled the sweep in later runs.)
4. **Which base task does the pipeline pick?** `newest_base_task_id` in `src/orchestration/pipeline.py` takes the most recently **created** non-archived task with that exact name. The code's comment explains why: ClearML's own lookup by name also returns archived tasks and skips `failed` ones, and sorting by last-update picked an old base task whose update time had been bumped by stopping it.

```python
tasks = Task.get_tasks(project_name=project, task_name=f"^{name}$", allow_archived=False)
return max(tasks, key=lambda t: t.data.created).id
```

**Check your understanding.** You push new code and run the pipeline without re-registering. Which code runs on the agent?
*Answer: the old commit, the one the newest base task was registered on.*

---

## 6. The agent on Kaggle

### 6.1 Mechanism

A Kaggle GPU notebook has no ClearML on it. `kaggle/start_agent.py` turns it into a worker: it passes your credentials, installs `clearml-agent`, and starts the daemon on queue `kaggle`. The notebook then blocks, polling the server. When the Kaggle session ends, the agent dies, and queued tasks wait until you start it again.

### 6.2 The script, in order

**File:** `kaggle/start_agent.py`, last cell of the notebook.

```python
# 1. credentials come from Kaggle Secrets, never from the code
os.environ["CLEARML_API_ACCESS_KEY"] = secrets.get_secret("CLEARML_KEY").strip()
os.environ["CLEARML_API_SECRET_KEY"] = secrets.get_secret("CLEARML_SECRET").strip()

# 2. optional: a private repo needs a git user and token
os.environ["CLEARML_AGENT_GIT_USER"] = secrets.get_secret("GIT_USER")

# 3. reuse Kaggle's CUDA torch inside the agent's venv instead of reinstalling
Path("~/clearml.conf").expanduser().write_text("agent { package_manager { system_site_packages: true } }")

# 4. install and start the daemon on the queue "kaggle", GPU 0
subprocess.run(["clearml-agent", "daemon", "--queue", QUEUE, "--gpus", "0"], check=True)
```

The agent does **not** switch the GPU on, and does not know what your code does. The machine needs the NVIDIA driver; the agent installs a matching torch (here it reuses Kaggle's, step 3); and the training code's own `torch.cuda.is_available()` choice does the rest.

**What you should see.** In the web UI, **Orchestration → Workers & Queues**: a worker listed on queue `kaggle`. In the notebook output, the agent waiting. When a task arrives: the clone, the venv build, then your training prints.

**Check your understanding.** A task sits in *Pending* and nothing runs. What do you check first?
*Answer: whether an agent is running and listening on that exact queue name (here `kaggle`; the pipeline controller also needs one on `services`, or run it with `--local`).*

---

## 7. The pipeline

### 7.1 Mechanism

The pipeline is *data first, ClearML second*. `plan()` turns `pipeline/*.yaml` into plain dictionaries (one per step); `build()` hands them to ClearML's `PipelineController`. The controller is itself a task. It clones each step's base task, enqueues it, waits for it, then starts the children. It trains nothing.

```
domain_check ──┐                    ┌─> train_building ─┐
               ├─> (both gates) ────┼─> train_road      ├─> serve_gate_post
serve_gate_pre ┘                    ├─> train_water     │
                                    └─> train_vegetation┘
```

With four classes that is **seven** steps. A step that exits non-zero fails, and its children are never created.

### 7.2 The config that describes it

**File:** `pipeline/pipeline_oem_segformer.yaml` (the others, `pipeline.yaml` and `pipeline_oem.yaml`, have the same shape).

```yaml
controller_queue: services       # where the controller task itself runs (or use --local)
steps:                           # base task name + the queue its agent listens on
  domain_check: {task: domain-check, queue: kaggle}
  serve_gate:   {task: serve-gate,   queue: kaggle}
  train:        {task: Unet-resnet34, queue: kaggle}
classes:                         # one model per class
  road: {data: oem_road, architecture: segformer, encoder: mit_b0_imagenet, loss: road}
  # building, water, vegetation likewise
params:       {data.clearml_dataset_id: null}   # on EVERY step (you pass the real id)
train_params: {preflight.enabled: false}        # train steps only: domain_check already ran
serve_params: {serve.memory_limit_gib: 16, serve.memory_margin_gib: 2, serve.cpu_limit: 4, serve.runner: auto}   # both serve gates
```

### 7.3 `plan()`: the config becomes steps

**File:** `src/orchestration/pipeline.py`. The core is one helper that writes every setting into the `Overrides/` section, the section `init_clearml` reads:

```python
def overrides(*param_dicts) -> dict:
    # {"architecture": "unet"} -> {"Overrides/architecture": "unet"}
    return {f"Overrides/{k}": str(v).lower() if isinstance(v, bool) else str(v) ...}
```

Then the dependency graph, in three lines:

```python
trains = [step(f"train_{n}", "train", ["domain_check", "serve_gate_pre"], {...}) for n in names]
return [step("domain_check", ...), step("serve_gate_pre", ...), *trains,
        step("serve_gate_post", "serve_gate", [t["name"] for t in trains], ...)]
```

- `domain_check` and `serve_gate_pre` have no parents, so they start together.
- Every `train_<class>` waits for **both** gates.
- `serve_gate_post` waits for **all** trains.

Each train step carries its class's `data`, `architecture`, `encoder` and `loss` as `Overrides/...`. That is the whole reason those four keys are in `clearml.tunable`.

`serve_gate_pre` is told what to build with `serve.spec`, a string made from the classes: `building=segformer:mit_b0_imagenet,road=...`. `serve_gate_post` is told `serve.source=tasks`, meaning "measure the real ONNX files the train steps produced".

### 7.4 `build()` and starting

```python
pipe = PipelineController(name=c.name, project=c.project, version=c.version, add_pipeline_tags=True)
for step in plan(c, classes):
    project, name = step.pop("base_task_project"), step.pop("base_task_name")
    pipe.add_step(**step, base_task_id=newest_base_task_id(project, name))
```

`add_pipeline_tags=True` puts a tag `pipe: <controller id>` on every step. The post-training serve gate uses that tag to find its sibling train steps (Part 8).

How it starts, from the flags in `main()`:

| Command | What runs where |
|---|---|
| `--dry-run` | prints the 7 steps; **no ClearML calls at all** |
| `--local` | the controller runs in your process; the steps still go to their queue (Kaggle) |
| `--local --steps-local` | controller and steps run in your process |
| (neither) | the controller is enqueued on `services` and runs on an agent there |
| `--queue kaggle` | sends **every step** to that queue, whatever the YAML says (not the controller) |
| `--param K=V` / `--train-param K=V` / `--serve-param K=V` | extra `Overrides` on every step / only train / only the serve gates |

If `--param data.clearml_dataset_id=<id>` is missing, the program stops with a message before creating anything.

### 7.5 Try it (no server needed)

```bash
python -m src.orchestration.pipeline --config pipeline/pipeline_oem_segformer.yaml --dry-run
```

**Predict, then run.** Expect 7 groups of two lines. The first line of each is `name  after <parents>  base=<base task>  queue=<queue>`; the second is the `Overrides/...` dictionary. `domain_check` and `serve_gate_pre` show `after -`. Each `train_<class>` shows both gates as parents. `serve_gate_post` lists four trains.

**Break it on purpose.** Add `--classes cars` and read the error, then run with `--classes road,water` and count the steps (expect 5, and a shorter `serve.spec`).
The error comes from `plan()`: `unknown classes ['cars']; pipeline.yaml has [...]`.

**Check your understanding.** A clone of the train base task gets `Overrides/loss: road`. Where does `road.yaml`'s weight of `pos_weight: 3.0` come from, if the pipeline never mentions it?
*Answer: from `recompose`. The changed key `loss=road` is applied as a Hydra config-group override on the agent, which loads `conf/loss/road.yaml`.*

---

## 8. Gates: stopping a bad run before it costs GPU hours

### 8.1 Mechanism

A gate is a normal task that decides pass or fail. A failure does two things (`fail_gate` in `src/common/clearml_utils.py`):

```python
task.mark_failed(status_reason=reason, status_message=message[:500])   # the UI shows why
sys.exit(2)                                                             # non-zero: the pipeline treats the step as failed
```

The pipeline needs no special callback. Children of a failed step are simply never created. Exit code 2 means "a gate was violated" everywhere in this project, so you can tell it from a crash.

Each check has a **mode**: `gate` fails the run, `diagnostic` only logs (every score is logged either way, to Scalars and as single values).

### 8.2 `domain_check`: the data gate

**Files:** `src/gates/domain_check.py` (the task), `src/gates/preflight.py` (the checks), `conf/preflight/default.yaml` (the limits).

| Check | Question | Default mode |
|---|---|---|
| `domain_shift` | Do train and val images look alike? A k-NN test on per-channel statistics: 0 = perfectly mixed, 1 = fully separated. | **gate**, fails above `max_shift: 0.5` |
| `label_balance` | Does each class have a similar pixel share in train and val? | diagnostic |
| `rarity` | Is a class too rare to learn or to be scored? (needs 10% of tiles to contain it, 1% of pixels on average, in each split) | diagnostic |

Only **domain shift** can stop a run by default. Switch another check to `gate` to make it stop one (the key is `preflight.<check>.mode`, and it is in `clearml.tunable`).

The same checks can run at the start of training (`preflight.enabled`), but the pipeline sets `preflight.enabled: false` on train steps, because `domain_check` already ran.

### 8.3 `serve_gate`: will the models fit in the production container?

**Files:** `src/gates/serve_gate.py`, `src/gates/serve_check.py`, `conf/serve/default.yaml`.

It runs **twice**, with a different `serve.source`:

| Step | `serve.source` | What it measures | Why then |
|---|---|---|---|
| `serve_gate_pre` | `random` | **untrained** models of the configured architectures, exported to ONNX | an untrained net costs the same to run as a trained one, so a design that can never fit is stopped before training |
| `serve_gate_post` | `tasks` | the real `onnx_shrunk` files of the sibling `train_<class>` steps, all together | confirms the finished models fit |

How `tasks` finds its siblings: it reads its own `pipe: <id>` tag (Part 7.4), lists tasks with that tag, keeps the ones named `train_*`, requires each to be `completed` or `published` with an `onnx` artifact, and downloads `onnx_shrunk` (the file production will get) plus `onnx_meta`.

The measurement runs in a **fresh process** (inside Docker when it answers, `serve.runner: auto`), so exporting or downloading beforehand does not inflate the peak memory. It reproduces the server's inference path: onnxruntime on CPU, a thread pool, 1280 x 1280 tiles, all models in one process. The limits are those of the production pod "Chisel Model": memory request 16 GiB (limit 32) and CPU request 4 (limit 8). The gate fails when the peak is above `memory_limit_gib - memory_margin_gib` = 16 - 2 = 14 GiB, inclusive.

> **Depends on where it runs.** The peak memory is exact anywhere, so the same rule applies. Only inside Docker (or a pod) are the limits also ENFORCED: the result says `limits_enforced` and `runner`. On a Kaggle notebook (no Docker) the runner is `process` and it measures Kaggle's machine, not production. `max_request_s` is `null` by default, which means latency is reported but not enforced.

### 8.4 A check before the pipeline: does production look like the training data?

**File:** `src/gates/production_shift.py`, reached by `--prod-dir` on the pipeline command.

```bash
python -m src.orchestration.pipeline --config pipeline/pipeline_oem_segformer.yaml \
    --prod-dir <folder of production images> --prod-root data/oem_416 --prod-stop \
    --param data.clearml_dataset_id=<id>
```

It runs on **your** machine before anything is created, and uploads nothing. It reuses the same k-NN test with production images as the candidate side, and compares against a baseline (train vs the dataset's own val), because a production score of 0.7 means little unless the baseline is 0.3. With `--prod-stop` and a score above `--prod-max-shift` (default 0.5) it exits with code 2 and does not launch. Without `--prod-stop` it only warns.

**Check your understanding.** `label_balance` is `diagnostic`. A class has almost no pixels in val. Does the pipeline stop?
*Answer: no. A diagnostic check only logs. Set `preflight.label_balance.mode=gate` (or the `rarity` check) to make it stop the run.*

---

## 9. Inside one `train_<class>` step

### 9.1 The order

**File:** `src/training/train.py`, `main()`. This is what the agent runs, top to bottom:

```
init_clearml            task, Overrides, recompose, Resolved
  -> save resolved_config.yaml + .hydra snapshot as artifacts
  -> resolve_root       fetch the dataset by id
  -> preflight gate     (skipped inside the pipeline)
  -> data fingerprint   which exact files (hashes) went into train / val
  -> training           Lightning, keeps best.ckpt by val/iou, early stopping (patience 8)
  -> sweep              every TTA x threshold on val, on the best checkpoint
  -> ONNX export        threshold taken at TTA "none" (the server runs no TTA)
  -> shrunk ONNX        weights stored as int8, about 4x smaller: the production file
  -> validate           IoU of both files through the server's own pre/post-processing
  -> metadata.json      config, versions, hashes, sweep results
  -> upload artifacts, then publish the task
```

### 9.2 What it leaves behind, and where to look

| Where in the UI | What | Written by |
|---|---|---|
| Configuration → Hyperparameters → **Overrides** | the editable keys, as run | `init_clearml` |
| … → **Resolved** | the final config, one field per value | `init_clearml` |
| … → **Run** | tile counts, data and weight hashes, GPU, precision, file hashes of the ONNX | `train.py` |
| Scalars | `train/loss`, `val/iou`, ... per epoch; sweep and `serve` scores | `ClearMLLogger`, `Reporter` |
| Artifacts | `resolved_config`, `hydra_snapshot`, `preflight`, `onnx`, `onnx_shrunk`, `onnx_meta`, `best_checkpoint`, `metadata` | `upload(...)` |
| Models | `best.ckpt` | captured automatically by ClearML |
| Status | *Published* (read-only) | `task.publish_on_completion(True)` |

The info file `<class>.onnx.json` records the threshold, the source task id and commit, and the sha256 of each file. A file in production can therefore be traced back to the run that made it.

> **A note from the code.** `train.py` has a comment that pipeline steps "have been seen to end as `completed` rather than `published`; cause not investigated." The serve gate accepts both, so it does not matter there.

**Check your understanding.** Why is the exported threshold taken at TTA `none` and not at the best TTA?
*Answer: the Chisel server does not run test-time augmentation, so the threshold that matters is the best one without it.*

---

## 10. The extras

### 10.1 Resume and init-from (both in `clearml.tunable`)

| Key | Means | What comes back |
|---|---|---|
| `train.resume_from` | continue a stopped run from a checkpoint (URL or local `.ckpt`) | epoch, optimizer, LR schedule and early-stopping state |
| `train.init_from` (+ `init_part`) | start a **new** run from the weights of a checkpoint | weights only; epoch and optimizer start fresh |
| `train.freeze_encoder`, `train.unfreeze_at_epoch` | train only the decoder, then optionally unfreeze | |

A URL is fetched with `StorageManager.get_local_copy`, which uses *this machine's* ClearML credentials. `apply_init_and_freeze` prints how many tensors it loaded and raises if the checkpoint does not match the model, so a wrong architecture does not train silently.

### 10.2 HPO (marked UNTESTED in the code)

`src/orchestration/hpo.py` clones the train base task many times with Optuna-chosen `Overrides/...` values. It is the same mechanism as the pipeline: edit `Overrides`, enqueue, read `val/iou`. Search space: `hpo/space.yaml`. Treat it as a draft.

---

## 11. Where this project differs from a textbook ClearML example

If you learned from a generic guide (hello-world scripts, `base-unet`, `tunable/`), these are the differences that will confuse you.

| Textbook | This project |
|---|---|
| `task.connect(dict, name="tunable")` | `name="Overrides"`, and values connected as **text** |
| apply every edited value | apply **only values that differ** from the original (so a group switch keeps its own weights) |
| `execute_remotely(...)` written in `main` | a config flag, default off; remote runs come from clones |
| edit `OmegaConf` in place | `hydra.compose` again with the overrides (`recompose`) |
| `pre_execute_callback` returns False to skip | a gate task **fails itself** with exit code 2; children are never created |
| base task found by name | newest **created**, non-archived, exact name |
| steps pass `${train.id}` | `serve_gate_post` finds siblings by the `pipe: <id>` tag |
| datasets by name | by **id**, passed as an override and so recorded on the task |
| one project, one queue | two queues: `kaggle` for steps, `services` for the controller |

---

## 12. Hands-on, when it fails, say it back

### 12.1 Checklist (in order; write "I expect to see ..." before each)

- [ ] `python -m src.orchestration.pipeline --config pipeline/pipeline_oem_segformer.yaml --dry-run` (Part 7.5; no server)
- [ ] The same with `--classes cars`, then `--classes road,water`; read the error and count steps
- [ ] An offline run: `python -m src.training.train clearml.enabled=false data=water data.root=data/loveda_multi train.epochs=1` (needs the data folder; expect printed `[title/series]` lines and no task)
- [ ] The same with `clearml.enabled=true`: find **Overrides**, **Resolved** and **Run** in the UI
- [ ] Break something: set a wrong key, e.g. `optimizer.lrr=0.1`, and read Hydra's error
- [ ] Register the three base tasks on the current commit; check each has a recent creation time
- [ ] Clone `Unet-resnet34` in the UI, change only `Overrides/optimizer.lr`, enqueue on `kaggle`; the console should print `config recomposed with remote overrides: {'optimizer.lr': ...}` with exactly one key
- [ ] Run the pipeline with `--train-param train.epochs=1` and watch the boxes turn from pending to finished
- [ ] Make a gate fail on purpose (e.g. `--param preflight.domain_shift.max_shift=0.0`) and see the children never start

### 12.2 When something fails

| Symptom | Likely cause | First thing to check |
|---|---|---|
| Task sits in *Pending* | no agent on that queue | Workers & Queues, the exact queue name |
| Pipeline never starts | no agent on `services` | start one, or use `--local` |
| Agent cannot clone | private repo without `GIT_USER` / `GIT_TOKEN`, or the commit was never pushed | the agent log, then `git log` against the remote |
| Clone runs old code | base task pinned to an older commit | Execution tab; register again, archive the old one |
| A new file is missing on the agent | it was untracked | the `[clearml] WARNING` line, then `git add` and push |
| An edited value is ignored | not in `clearml.tunable`, or edited under **Resolved** | the list in `conf/config.yaml`; edit **Overrides** |
| `loss=road` ignored the road weights | the code re-applied unchanged keys (do not undo the "changed only" rule) | Hyperparameters → Resolved shows what really ran |
| A setting you set is silently different in every clone | extra arguments were baked in at registration | register with no arguments; check `Args/overrides` on the base task |
| Step stopped with exit code 2 | a gate was violated | the failed task's status message, then `preflight.json` / `serve_gate.json` |
| `serve.source=tasks must run as a pipeline step` | `serve_gate_post` started by hand, so it has no `pipe:` tag | run it through the pipeline |
| `cuda available: False` on a GPU machine | driver missing or a CPU-only torch was installed | the console, the package-install step |
| protobuf / onnx import error on Kaggle | onnx >= 1.19 next to Kaggle's protobuf 5 | the pins in `init_clearml` |

### 12.3 Say it back

After a few days, close this guide and explain, in your own words and without looking: laptop, server, git, agent, GPU; then what `Overrides` is, why only changed keys are applied, and why the gate fails with exit code 2. Redraw the Part 1 diagram, and the 7-step pipeline, from memory. The parts you cannot reproduce are the ones to reread.

---

## 13. Where to look in the web UI after a run

**Mechanism.** Everything below was written by the code in Parts 3 and 9, into the task's own page. You do not need to search: open the step's task, then go tab by tab. The names in the table are the exact strings the code uses, so you can match them.

### 13.1 Finding the run

1. Left sidebar, **Pipelines**: the run `gated-training-per-class-oem-segformer` (or the name in your `pipeline/*.yaml`) shows boxes and arrows, one box per step.
2. Click a box: it opens that step's normal task page. Or find it under **Projects → chisel-segmentation → Experiments** by name (`domain_check`, `serve_gate_pre`, `train_road`, ...).
3. Tasks of one pipeline run share the tag `pipe: <controller id>`.

### 13.2 Tab by tab, for a `train_<class>` step

| Tab | Look for | Comes from |
|---|---|---|
| **Info** (Execution) | repo, commit, entry command `python -m src.training.train`. The commit is the one the base task was pinned to | the base task |
| **Configuration → Hyperparameters → Overrides** | the tunable keys. In a pipeline step, `architecture`, `encoder`, `data`, `loss`, `data.clearml_dataset_id` hold the pipeline's values | `init_clearml`, the pipeline's `parameter_override` |
| … **→ Resolved** | the final config, one row per value. Use it to confirm what really ran | `init_clearml` |
| … **→ Run** | tile counts, data and weight hashes, device, precision, GPU, sha256 of the ONNX files | `train.py` |
| **Scalars** | `train` (loss, lr), `val` (loss, iou, f1, precision, recall), sweep results, `preflight/...`, `serve/...` | `ClearMLLogger`, `Reporter` |
| **Plots** | label-balance histograms (`preflight/label_balance/<class>`), tables | `Reporter.histogram`, `Reporter.table` |
| **Debug samples** | `val/samples_<name>`: prediction (red) against ground truth (green) | `ClearMLLogger.report_image` |
| **Artifacts** | `onnx`, `onnx_shrunk`, `onnx_meta`, `best_checkpoint`, `metadata`, `resolved_config`, `hydra_snapshot`, `preflight` | `upload(...)` |
| **Models** (or the Output Model) | `best.ckpt` | captured automatically |
| **Console** | the `[run]`, `[init]`, `[resume]` lines, `config recomposed with remote overrides: {...}`, and any gate failure message | prints |

### 13.3 For a gate step

| Step | Look for |
|---|---|
| `domain_check` | Scalars `preflight/domain_shift` (`shift_score`, `passed`), `preflight/rarity`, `preflight/label_balance`; artifact `preflight` |
| `serve_gate_pre` / `serve_gate_post` | Scalars `serve` (`request_mean_s`, `request_p95_s`, `peak_rss_gib`, `cpu_cores_busy`, `threads_in_use`, `passed`) and `serve/per_model_s`; artifact `serve_gate` |
| a failed gate | status **Failed**, with the reason (`preflight_gate` or `serve_gate`) and the first 500 characters of the message in the status message |

### 13.4 Try it, and add your own screenshots

After your first pipeline run, spend ten minutes on this, with a prediction first:

- [ ] Open the Pipelines page and find the 7 boxes. Predict which two start first (`domain_check` and `serve_gate_pre`).
- [ ] Open `train_road`, then **Overrides**: which values did the pipeline set, and which are still the base task's?
- [ ] Open **Resolved** and find `loss.pos_weight`. Is it 3.0? Where in `conf/` does it come from?
- [ ] Open **Artifacts** and download `onnx_meta`. Find the threshold and the source commit.
- [ ] Open the gate that failed (if one did) and read its status message.

Paste a screenshot under each item, to build your own picture of the UI:

```
[ screenshot: Pipelines page, 7 boxes ]
[ screenshot: train_road, Overrides tab ]
[ screenshot: train_road, Artifacts tab ]
[ screenshot: serve_gate_post, Scalars: serve ]
```

> **Unsure.** Tab names and layout can differ between ClearML server versions. The scalar and artifact names above come from the code and will match; the tab labels are from memory of the hosted UI and may be slightly different on yours.

**Check your understanding.** You want to know which data a finished `train_road` run used. Which two places tell you?
*Answer: **Overrides** holds `data.clearml_dataset_id` (the dataset version), and **Run** holds the per-split tile counts and sha256 hashes (the exact files).*

---

## Appendix: file map for this guide

| File | Part |
|---|---|
| `conf/config.yaml` (`clearml:` block, `tunable`) | 3.2 |
| `src/common/clearml_utils.py` (`init_clearml`, `recompose`, `fail_gate`) | 3, 8.1 |
| `src/training/logger.py` | 3.5 |
| `src/data/upload.py`, `src/data/tiles.py` (`resolve_root`) | 4 |
| `src/gates/domain_check.py`, `src/gates/serve_gate.py` (base task names) | 5, 8 |
| `kaggle/start_agent.py` | 6 |
| `pipeline/*.yaml`, `src/orchestration/pipeline.py` | 7 |
| `src/gates/preflight.py`, `conf/preflight/default.yaml`, `conf/serve/default.yaml` | 8 |
| `src/gates/production_shift.py` | 8.4 |
| `src/training/train.py`, `src/export_onnx.py` | 9, 10 |
| `src/orchestration/hpo.py`, `hpo/space.yaml` | 10.2 |
