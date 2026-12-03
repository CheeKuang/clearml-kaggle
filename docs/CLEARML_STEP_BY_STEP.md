# ClearML step by step, using this repo

## How to use this guide

This guide teaches ClearML **on its own**, before Hydra, Lightning or the real pipeline. There are nine short
lessons. Each one adds **one** idea, with a script of 5 to 20 lines in `docs/learn_clearml/`, and ends by showing
the same idea in your real code.

**The running example.** A pretend "road training" run. It starts as a script that prints one line (lesson 1). Then
it sends a made-up road IoU (2), gets settings you can edit (3), saves a sidecar file (4), reads a tiny dataset (5),
is run by an agent instead of you (6), and is guarded by a gate (7). In lesson 8 you find all of that in
`src/training/train.py`.

**Every output in this guide is real.** Each script was run on this Mac on 2026-11-23 against your ClearML server
(app.clear.ml), in a separate project called **`learn-clearml`**, with an agent on a practice queue called
**`learn`**. Your `chisel-segmentation` project and the `kaggle` queue were not touched. Your ids will differ when you
run the scripts. Two lines that appear in almost every run were cut after lesson 1 (see there).

**"Break it" exercises were not run here.** They are for you: predict first, then run. Where the result is not
certain, the text says what to look for instead of what you will see.

**Every lesson has the same parts:** the one idea, what happens, in layman's terms, the script, the output, how to
read it, where to look in the web page, the same thing in your code, why it is done this way, a check question, and
something to break on purpose.

| Lesson | The one idea | Scripts |
|---|---|---|
| 0 | Three parts: library, server, agent | `lesson_0_check.py` |
| 1 | A **Task** records one run | `lesson_1_task.py` |
| 2 | Send numbers: curves and single values | `lesson_2_numbers.py`, `lesson_2_read.py` |
| 3 | **Parameters**: settings a clone can change | `lesson_3_settings.py`, `lesson_3_clone.py` |
| 4 | **Artifacts**: files stored with a run | `lesson_4_files.py`, `lesson_4_read.py` |
| 5 | **Datasets**: frozen data, fetched by id | `lesson_5_dataset.py`, `lesson_5_read.py` |
| 6 | **Queue + agent**: someone else runs it | `lesson_6_job.py`, `lesson_6_enqueue.py` |
| 7 | **Pipeline**: runs in order, a gate can stop it | `lesson_7_gate.py`, `lesson_7_train.py`, `lesson_7_pipeline.py` |
| 8 | Find all of it in your own code | `lesson_8_map.py` |

Run every script from the repo root with the project's Python: `.venv/bin/python docs/learn_clearml/<script>`.

---

## Lesson 0: the three parts of ClearML

### The one idea

ClearML is not one program. It is **three parts** that talk over the internet:

```
YOUR SCRIPT  (the Python library "clearml": pip install clearml)
   Task.init(...)              ── API call ─────>  api.clear.ml     database of Tasks
   logger.report_scalar(...)   ── API call ─────>  app.clear.ml     the web page
   upload_artifact(...)        ── file upload ──>  files.clear.ml   file storage
                                                         ▲
AGENT  (the program "clearml-agent", on any machine)     │
   waits on a queue, runs the Task's code  ── asks for work, sends results back
```

- **Library**: the `clearml` package inside your script. It does nothing on its own; it sends things to the server.
- **Server**: stores everything (runs, numbers, files) and shows it on a web page. It never runs your code.
- **Agent**: a separate program that takes runs from a **queue** (a named to-do list on the server) and executes
  them. Your Kaggle notebooks run one. Lesson 6 runs one on your Mac.

The library finds the server and your keys in **`~/clearml.conf`** (made once with `clearml-init`). Its server lines
on this Mac *(read here; the access keys are left out on purpose)*:

```
    api_server: https://api.clear.ml
    web_server: https://app.clear.ml/
    files_server: https://files.clear.ml
```

> **In layman's terms:** the library is a reporter in your lab, the server is the newspaper's archive and website,
> and the agent is a freelancer who picks up assignments from the archive's job board.

### The script: `docs/learn_clearml/lesson_0_check.py`

```python
from clearml import Task

projects = Task.get_projects()                     # one API call, with the keys in ~/clearml.conf
print(len(projects), "projects on the server, e.g.", sorted(p.name for p in projects)[:3])
```

### Output *(run here)*

```
28 projects on the server, e.g. ['ClearML - Nvidia Framework Examples', 'ClearML - Nvidia Framework Examples/Clara', 'ClearML - Nvidia Framework Examples/TLTv3']
```

**How to read it:** the library reached the server and your keys were accepted. The first projects listed are the
examples ClearML puts in every new account; `chisel-segmentation` and (after lesson 1) `learn-clearml` are among the
28.

**Same thing in your code:** every script in `src/` relies on `~/clearml.conf` the same way. On Kaggle there is no
such file: `kaggle/start_agent.py` sets the keys from Kaggle Secrets instead (`CLEARML_HOW_IT_WORKS.md` section 6.2).

**Check your understanding.** *Does the ClearML server run your training?*
Answer: **no.** The server only stores and shows. Code runs either in your own process (you ran the script) or in an
agent's process (lesson 6).

**Break it:** rename `~/clearml.conf` for a moment and run the script again. Look for what the library says about
missing credentials or configuration, then rename the file back.

---

## Lesson 1: a Task records one run

### The one idea

**`Task.init()`** creates a **Task**: a record on the server of one run of your script. From that line on, the
library quietly copies to the server: the console output, which git repository, branch and commit the script came
from, the uncommitted changes, the installed packages, and the machine's CPU and memory use.

```
python lesson_1_task.py
   │ Task.init(project_name="learn-clearml", task_name="lesson 1: road run")
   ├──> server: new Task 50d639e8..., status "in_progress"
   │    stores: repo + commit + diff, packages, console lines (as they are printed)
   │ print(...)            ──> console tab
   └ script ends           ──> status "completed"
```

> **In layman's terms:** a lab notebook that writes itself. You run the experiment as usual; the notebook notes the
> date, which recipe version you used, what you said out loud, and how it ended.

### The script: `docs/learn_clearml/lesson_1_task.py`

```python
from clearml import Task

task = Task.init(project_name="learn-clearml", task_name="lesson 1: road run")   # creates the record on the server

print("pretending to train a road model...")
print("task id:", task.id)
print("web page:", task.get_output_log_web_page())
```

### Output, first run *(run here)*

```
ClearML Task: created new task id=50d639e80dbe409d96b3eceeea685dea
ClearML results page: https://app.clear.ml/projects/21ddd24dfeb54853b51494154e9f6c1e/tasks/50d639e80dbe409d96b3eceeea685dea/output/log
2026-11-23 22:12:53,715 - clearml.resource_monitor - WARNING - Could not fetch GPU stats: NVML Shared Library Not Found
pretending to train a road model...
task id: 50d639e80dbe409d96b3eceeea685dea
web page: https://app.clear.ml/projects/21ddd24dfeb54853b51494154e9f6c1e/tasks/50d639e80dbe409d96b3eceeea685dea/output/log
ClearML Monitor: GPU monitoring failed getting GPU reading, switching off GPU monitoring
```

**How to read it:**
- Line 1-2: `Task.init` created the Task and printed its web page.
- The `NVML` warning and the last line: the resource monitor looks for an NVIDIA GPU to chart its use. A Mac has
  none, so it switches GPU charts off. Harmless. **These two lines appear in every run on this Mac and are left out
  of the outputs below.**
- The rest is your own `print`.

### What ClearML recorded about the code *(read back from the server here)*

```
status: completed
repository: https://github.com/CheeKuang/clearml-kaggle.git
branch: refactor/layout
commit: f4116044c598931a861bb7d8335065cdad33a462
entry_point: docs/learn_clearml/lesson_1_task.py
diff length: 44887
diff mentions lesson_1: False
```

Read this carefully, because it explains the most common remote failure:
- ClearML stored **where the code lives** (repo, branch, commit) and **which file to run**, not the file itself.
- The **diff** (44,887 characters) holds your *uncommitted changes to files git already tracks*.
- `lesson_1_task.py` is a **new, untracked** file, so it is **not in the diff**. An agent that clones the repo at
  commit `f411604` and applies the diff would not find it. Lesson 6 runs into this and shows the way around it.

### Output, second run *(run here)*: a surprise

```
ClearML Task: overwriting (reusing) task id=50d639e80dbe409d96b3eceeea685dea
...
task id: 50d639e80dbe409d96b3eceeea685dea
```

The **same id**. By default `Task.init` **reuses** the previous Task when it has the same project and name, was
run from this machine, and holds no artifacts or models yet (the option `reuse_last_task_id`, default `True`; the
window is `sdk.development.task_reuse_time_window_in_hours = 72` in the agent's config print-out of lesson 6). It is
meant to stop quick re-runs filling your project with junk.

> **Correction.** Earlier in our conversation I said "run the same script twice and you get two Tasks". That is
> wrong for the default settings: you get **one**, overwritten. Your project gets two because it passes
> `reuse_last_task_id=False` (`src/common/clearml_utils.py:172-174`), so every training run keeps its own record.

### In the web page

Projects → `learn-clearml` → `lesson 1: road run`:
- **Console**: your two lines plus ClearML's own.
- **Execution**: repository, commit, *Uncommitted changes* (the diff), *Installed packages*. ClearML's own example
  of this tab: `images/clearml_ss/webapp_exp_source_code.png`, and of the diff:
  `images/clearml_ss/webapp_exp_uncommitted_changes.png`.
- **Info**: status, started, duration, worker ("local" here).

### Same thing in your code

| | Lesson 1 | Your code |
|---|---|---|
| Create the record | `Task.init(project_name, task_name)` | `src/common/clearml_utils.py:172-174`, with `task_type=training`, `tags`, `output_uri`, `reuse_last_task_id=False` |
| Packages the library cannot guess | — | `Task.add_requirements(...)` before `Task.init` (`_declare_packages`, lines 159-165) |
| Warn about untracked files | — | lines 153-155: the same trap you just saw in "diff mentions lesson_1: False" |

**Why record the commit, not the file?** A commit is an exact, permanent version of every file in the repo. Copying
one file would miss the modules it imports (`src/data/tiles.py` imports from `src/common/offline.py`, and so on).

**Check your understanding.** *You run `train.py` on your Mac with an uncommitted edit to `src/training/module.py`.
Will a clone of that Task on Kaggle include your edit?*
Answer: **yes, for a clone of that run**, because `module.py` is tracked: the edit is in the recorded diff, and an
agent applies the diff after checking out the commit. A brand-new file under `src/` would **not** be included. That
is why `init_clearml` warns about untracked files. (A pipeline clones base Tasks registered *earlier*, so an edit made
after registering is in no diff: see `PIPELINE_START_TO_END.md` section 1.)

**Break it:** change the script's `task_name` to `"lesson 1: road run v2"` and run it twice. Expect "created new
task" the first time and "overwriting (reusing)" the second.

---

## Lesson 2: send numbers

### The one idea

`task.get_logger()` gives you a **Logger**. Two calls cover almost everything:
- `report_scalar(title, series, value, iteration)`: **one point of a curve**. Same title = same chart; each series is
  one line on it; `iteration` is the x axis (the epoch).
- `report_single_value(name, value)`: **one number** with no x axis, for example the best IoU. It becomes a column in
  the experiments table.

> **In layman's terms:** `report_scalar` is plotting your weight on a chart every morning; `report_single_value` is
> writing your best time on the front of the folder.

### The script: `docs/learn_clearml/lesson_2_numbers.py`

```python
import math

from clearml import Task

task = Task.init(project_name="learn-clearml", task_name="lesson 2: numbers")
logger = task.get_logger()

for epoch in range(5):
    iou = round(0.6 * (1 - math.exp(-(epoch + 1) / 2)), 3)      # a made-up road IoU: rises, then flattens
    loss = round(1 - iou, 3)
    logger.report_scalar(title="val", series="iou", value=iou, iteration=epoch)       # one point of a curve
    logger.report_scalar(title="train", series="loss", value=loss, iteration=epoch)
    print(f"epoch {epoch}: iou {iou}  loss {loss}")

logger.report_single_value(name="best_val_iou", value=iou)                           # one number, no curve
print("task id:", task.id)
```

### Output *(run here)*

```
ClearML Task: created new task id=b5d32fa2552f4ef1861c8f00dda60b4b
ClearML results page: https://app.clear.ml/projects/21ddd24dfeb54853b51494154e9f6c1e/tasks/b5d32fa2552f4ef1861c8f00dda60b4b/output/log
epoch 0: iou 0.236  loss 0.764
epoch 1: iou 0.379  loss 0.621
epoch 2: iou 0.466  loss 0.534
epoch 3: iou 0.519  loss 0.481
epoch 4: iou 0.551  loss 0.449
task id: b5d32fa2552f4ef1861c8f00dda60b4b
```

Check one number by hand: epoch 0 is `0.6 x (1 - e^(-1/2)) = 0.6 x (1 - 0.6065) = 0.6 x 0.3935 = 0.236`.

### Read the numbers back from the server: `docs/learn_clearml/lesson_2_read.py`

```python
import sys

from clearml import Task

task = Task.get_task(task_id=sys.argv[1])
curve = task.get_reported_scalars()["val"]["iou"]          # {"x": iterations, "y": values}
print("val/iou x:", curve["x"])
print("val/iou y:", curve["y"])
print("last values:", task.get_last_scalar_metrics()["val"]["iou"])
```

Run: `.venv/bin/python docs/learn_clearml/lesson_2_read.py b5d32fa2552f4ef1861c8f00dda60b4b`

```
val/iou x: [0, 1, 2, 3, 4]
val/iou y: [0.23600000143051147, 0.3790000081062317, 0.4659999907016754, 0.5189999938011169, 0.5509999990463257]
last values: {'last': 0.551, 'min': 0.236, 'max': 0.551}
```

**How to read it:**
- A **different script**, run later, got the curve from the **server**: the numbers no longer live in your process.
- `0.23600000143051147` instead of `0.236`: the server stores scalars as 32-bit floats, and `0.236` has no exact
  32-bit form. The 8th digit onwards is noise; ignore it.
- `last / min / max` is what the experiments table shows per curve, without loading the whole curve.

### In the web page

**Scalars** tab: a chart `val` with the line `iou` and a chart `train` with `loss`, x axis 0 to 4. The single value
appears under *Summary* at the top. ClearML's own example: `images/clearml_ss/webapp_single_scalar_plot.png`.

### Same thing in your code

| | Lesson 2 | Your code |
|---|---|---|
| One point per epoch | `logger.report_scalar("val", "iou", iou, epoch)` | `src/training/logger.py:45-47`: Lightning calls it for every `self.log("val/iou", ...)`; the key `"val/iou"` is split into title `val`, series `iou` |
| One final number | `report_single_value("best_val_iou", ...)` | `Reporter.single` (`src/common/clearml_utils.py:79-82`), used by `train.py:330` (`best_val_iou`) and the sweep (`sweep_best_threshold`) |
| A table, a histogram, a picture | — | `Reporter.table` (sweep table), `Reporter.histogram` (label balance), `report_image` (the red/green overlay, `logger.py:50-51`) |

**Why not just print the numbers?** A print is one line of text in one run. A scalar is data: you can chart it,
compare it across 20 runs in *Compare*, sort the experiments table by it, and an HPO job can read it as its goal.

**Check your understanding.** *You call `report_scalar("val", "iou", ...)` and `report_scalar("val", "f1", ...)`. How
many charts appear?*
Answer: **one** chart (title `val`) with **two** lines (`iou`, `f1`). That is why your training shows `val/iou`,
`val/f1`, `val/precision` and `val/recall` on one `val` chart.

**Break it:** report the same series twice at the same iteration with different values (`0.5` then `0.9` at
iteration 0), then run `lesson_2_read.py` on it. Predict first: one point or two at x = 0, and which value?

---

## Lesson 3: parameters, the settings a clone can change

### The one idea

`task.connect(settings_dict, name="Settings")` does **two different things depending on who runs the script**:

| Who runs it | What `connect` does |
|---|---|
| **You** (`python lesson_3_settings.py`) | **records** the dict on the server, under the section `Settings` of the *Hyperparameters* tab, and returns it unchanged |
| **An agent**, running a clone someone edited | **returns the edited values** from the server instead of the ones written in the code |

A **clone** is a copy of a Task with status *Draft*: same code, same settings, no results. You edit its settings,
then hand it to an agent (lesson 6).

> **In layman's terms:** the master recipe says "bake 5 minutes". You photocopy it, cross out 5 and write 2, and pin
> the copy on the board. The baker follows the copy, not the master.

### The script: `docs/learn_clearml/lesson_3_settings.py`

```python
from clearml import Task

task = Task.init(project_name="learn-clearml", task_name="lesson 3: settings")
settings = {"epochs": 5, "lr": 0.0003, "data": "oem_road"}
settings = task.connect(settings, name="Settings")     # here: records them. On an agent: returns the edited values
print("running with", settings)
print("task id:", task.id)
```

### Output *(run here)*

```
ClearML Task: created new task id=72311a41063e4c43992d63d99aa5f9a1
ClearML results page: https://app.clear.ml/projects/21ddd24dfeb54853b51494154e9f6c1e/tasks/72311a41063e4c43992d63d99aa5f9a1/output/log
running with {'epochs': 5, 'lr': 0.0003, 'data': 'oem_road'}
task id: 72311a41063e4c43992d63d99aa5f9a1
```

Run by you, so `connect` changed nothing: the values are the ones in the code.

### Clone it and edit one setting: `docs/learn_clearml/lesson_3_clone.py`

```python
import sys

from clearml import Task

base = Task.get_task(task_id=sys.argv[1])
clone = Task.clone(source_task=base, name="lesson 3: clone, 2 epochs")    # a new Task, status "created" (draft)
clone.set_parameter("Settings/epochs", 2)                                 # <section>/<key>, as in the web page
print("clone id:", clone.id, "status:", clone.status)
print("base  epochs:", base.get_parameter("Settings/epochs"))
print("clone epochs:", clone.get_parameter("Settings/epochs"))
```

Run: `.venv/bin/python docs/learn_clearml/lesson_3_clone.py 72311a41063e4c43992d63d99aa5f9a1`

```
clone id: d0fe891de0ae43388a42eeea518d9b1d status: created
base  epochs: 5
clone epochs: 2
```

**How to read it:** the clone is a separate Task (`d0fe...`) in status `created` (shown as *Draft* in the web page).
Only its copy says 2. Nothing has run yet: a clone is a **work order**, not a result. Lesson 6 gives a clone like
this to an agent and shows the script really using 2.

### In the web page

`lesson 3: settings` → **Configuration → Hyperparameters → Settings**: `data`, `epochs`, `lr`. Open the clone: the
same section with `epochs = 2`, and on a draft the values are **editable** (that is the UI way of doing
`set_parameter`). ClearML's own example of the Hyperparameters tab: `images/clearml_ss/webapp_tracking_22.png`.

### Same thing in your code

Your code connects a dict too, under the name **`Overrides`**, then rebuilds the Hydra config from what comes back:

```python
# src/common/clearml_utils.py:177-202 (inside init_clearml, right after Task.init)
state = {k: _fmt(...) for k in c.tunable ...}                 # the keys of clearml.tunable in conf/config.yaml
original = dict(state)
tunables = {k: _fmt(v) for k, v in task.connect(state, name="Overrides").items()}   # lesson 3, exactly
if changed := {k: v for k, v in tunables.items() if v != original.get(k)}:
    cfg = recompose(hc, changed)                              # Hydra again, with the edited values
```

The pipeline is the one doing `set_parameter`: `Overrides/data = oem_road` on the `train_road` clone
(`src/orchestration/pipeline.py:51-60`). `PIPELINE_START_TO_END.md` Stage E explains why only **changed** keys are
applied.

**Why `connect` and not "read the settings from a file"?** A file belongs to a commit; editing it means a new commit
and a new base Task. `connect` lets you (or a pipeline, or HPO) change a setting **per run** without touching the
code.

**Check your understanding.** *You run `lesson_3_settings.py` again yourself after editing the clone. Does it print
`epochs: 2`?*
Answer: **no**, `5`. The edit is on the clone, and you ran the original script locally, where `connect` only records.

**Break it:** in the web page, open the clone `d0fe...` and set `epochs` to `abc`. Then read it back with a two-line
script (`Task.get_task(task_id=...).get_parameter("Settings/epochs")`). Expect the text `abc`: the server stores
parameters as **text** and checks nothing. Your code's `_fmt` and `_quote` (`clearml_utils.py:122-136`) exist because of
that.

---

## Lesson 4: artifacts, the files a run leaves behind

### The one idea

`task.upload_artifact(name, artifact_object=...)` stores a **file** (or a Python object) with the Task, on the
files server (`files.clear.ml`). Any other script, on any machine, can fetch it later by the Task's id and the
artifact's name.

```
lesson_4_files.py   upload_artifact("onnx_meta", road.onnx.json)
                        ──> files.clear.ml, linked to Task 40fe6fe7...
lesson_4_read.py    Task.get_task("40fe...").artifacts["onnx_meta"].get_local_copy()
                        ──> ~/.clearml/cache/...road.onnx.json
```

> **In layman's terms:** you put the finished product in a numbered box in the shared warehouse. Anyone with the box
> number can pick it up, today or next month, without asking you.

### The script: `docs/learn_clearml/lesson_4_files.py`

```python
import json
import tempfile
from pathlib import Path

from clearml import Task

task = Task.init(project_name="learn-clearml", task_name="lesson 4: files")
sidecar = Path(tempfile.mkdtemp()) / "road.onnx.json"            # a stand-in for the real pipeline's sidecar
sidecar.write_text(json.dumps({"classes": ["road"], "threshold": 0.55}))

task.upload_artifact("onnx_meta", artifact_object=str(sidecar))           # a file: uploaded as it is
task.upload_artifact("summary", artifact_object={"best_val_iou": 0.62})   # a dict: stored as JSON
print("task id:", task.id)
task.close()                                                              # waits until the uploads are done
```

### Output *(run here)*

```
ClearML Task: created new task id=40fe6fe7461545e7a4a539af6b0cceae
ClearML results page: https://app.clear.ml/projects/21ddd24dfeb54853b51494154e9f6c1e/tasks/40fe6fe7461545e7a4a539af6b0cceae/output/log
task id: 40fe6fe7461545e7a4a539af6b0cceae
2026-11-23 22:16:17,429 - clearml.Task - INFO - Waiting for repository detection and full package requirement analysis
2026-11-23 22:16:19,034 - clearml.Task - INFO - Finished repository detection and package analysis
```

The two `INFO` lines come from `task.close()`: it waits for the background work (repository and package detection,
uploads) to finish before the script exits. Without it, a very short script could end before its upload is done.

### Fetch the files from another script: `docs/learn_clearml/lesson_4_read.py`

```python
import sys

from clearml import Task

task = Task.get_task(task_id=sys.argv[1])
print("artifacts:", list(task.artifacts))
path = task.artifacts["onnx_meta"].get_local_copy()       # downloads into the local cache, returns the path
print("downloaded to:", path)
print("content:", open(path).read())
print("summary:", task.artifacts["summary"].get())        # .get() turns it back into a Python object
```

Run: `.venv/bin/python docs/learn_clearml/lesson_4_read.py 40fe6fe7461545e7a4a539af6b0cceae`

```
artifacts: ['onnx_meta', 'summary']
downloaded to: /Users/khoocheekuang/.clearml/cache/storage_manager/global/e0a29ea9147878ce32bd72bc5cac1ca4.road.onnx.json
content: {"classes": ["road"], "threshold": 0.55}
summary: {'best_val_iou': 0.62}
```

**How to read it:** `get_local_copy()` downloads into **`~/.clearml/cache`** and returns that path; a second call
reuses the cached file. `get()` goes one step further for objects: the dict comes back as a dict.

### In the web page

`lesson 4: files` → **Artifacts**: `onnx_meta` (a file, with a download link) and `summary` (with a preview of the
JSON).

### Same thing in your code

| | Lesson 4 | Your code |
|---|---|---|
| Upload | `upload_artifact("onnx_meta", path)` | `upload()` in `src/training/train.py:69-74`: `onnx`, `onnx_shrunk`, `onnx_meta`, `best_checkpoint`, `metadata`, `run_config` |
| Fetch from another Task | `Task.get_task(id).artifacts[...].get_local_copy()` | `serve_gate_post` fetches every `train_<class>`'s `onnx_shrunk` + `onnx_meta`: `src/gates/serve_gate.py:60-61` |
| Fetch by URL | — | `train.resume_from` / `init_from`: `StorageManager.get_local_copy(url)` (`train.py:65, 160`) |

**Why artifacts and not "copy the file to a shared folder"?** The artifact is tied to the Task that made it: its
commit, settings and scores. A file in a folder has no history. That link is what lets the sidecar's `task_id` point
from a production model back to its training run.

**Check your understanding.** *A Kaggle agent uploads `onnx_shrunk` and then the Kaggle session ends. Can you still
download the file?*
Answer: **yes.** The file is on `files.clear.ml`, not on Kaggle. Only what was never uploaded is lost.

**Break it:** ask for an artifact that does not exist: `task.artifacts["onnx"]`. Expect a `KeyError: 'onnx'`: the
`artifacts` attribute is a plain dictionary of what was uploaded.

---

## Lesson 5: datasets, frozen data fetched by id

### The one idea

A **Dataset** is a special Task that holds a folder of files. Four steps make one, and then it is fetched **by id**:

```
Dataset.create(...)  ->  add_files(folder)  ->  upload()  ->  finalize()          (once, on your Mac)
Dataset.get(dataset_id=...).get_local_copy()  ->  a local, read-only folder        (every run, any machine)
```

After `finalize()` the Dataset **cannot change**. A changed folder becomes a **new** Dataset with a new id (optionally
a child of the old one, storing only the difference).

> **In layman's terms:** a sealed, numbered envelope of photos. Whoever trains asks for envelope `2e2e...` and gets
> exactly those photos. If you fix a photo, you seal a new envelope with a new number.

### The script: `docs/learn_clearml/lesson_5_dataset.py`

```python
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from clearml import Dataset

root = Path(tempfile.mkdtemp()) / "mini_road"            # the same layout as data/oem_416, three tiny crops
for split, names in (("train", ["aachen_10_0_0", "aachen_10_0_417"]), ("val", ["vienna_3_0_0"])):
    for sub in ("images", "masks"):
        (root / split / sub).mkdir(parents=True)
    for n in names:
        Image.fromarray(np.full((8, 8, 3), 120, np.uint8)).save(root / split / "images" / f"{n}.png")
        Image.fromarray(np.full((8, 8), 4, np.uint8)).save(root / split / "masks" / f"{n}.png")   # all road (id 4)

ds = Dataset.create(dataset_project="learn-clearml", dataset_name="mini-road")
ds.add_files(path=str(root))
ds.upload()
ds.finalize()                                           # read-only from now on
print("dataset id:", ds.id)
```

### Output *(run here)*

```
ClearML results page: https://app.clear.ml/projects/9fa6f674fa5948dc96d08291918c8e60/tasks/2e2e911c2f864f6ca321be754f8f21c7/output/log
ClearML dataset page: https://app.clear.ml/datasets/simple/9fa6f674fa5948dc96d08291918c8e60/experiments/2e2e911c2f864f6ca321be754f8f21c7
Generating SHA2 hash for 6 files
100%|██████████| 6/6 [00:00<00:00, 4738.43it/s]
Hash generation completed
Uploading dataset changes (6 files compressed to 1.24 KiB) to https://files.clear.ml
File compression and upload completed: total size 1.24 KiB, 1 chunk(s) stored (average size 1.24 KiB)
dataset id: 2e2e911c2f864f6ca321be754f8f21c7
```

**How to read it:**
- The dataset id `2e2e...` is **also a Task id**: the "results page" link is the Dataset's own Task.
- `SHA2 hash for 6 files`: 3 images + 3 masks. Each file's fingerprint lets a later version store only files that
  changed.
- The files are zipped into one **chunk** and uploaded (1.24 KiB here; your `oem-416` is about 2.25 GiB).

### Use it by id: `docs/learn_clearml/lesson_5_read.py`

```python
import sys

from clearml import Dataset

ds = Dataset.get(dataset_id=sys.argv[1])
print("files:", sorted(ds.list_files()))                 # from the dataset's record: nothing downloaded yet
folder = ds.get_local_copy()                             # downloads once, then reuses the cache
print("local copy:", folder)
ds.add_files(path=folder)                                # try to change a finalized dataset: the SERVER refuses
print("still the same files:", len(Dataset.get(dataset_id=sys.argv[1]).list_files()))
```

Run: `.venv/bin/python docs/learn_clearml/lesson_5_read.py 2e2e911c2f864f6ca321be754f8f21c7` *(output trimmed at
the `...`)*

```
files: ['train/images/aachen_10_0_0.png', 'train/images/aachen_10_0_417.png', 'train/masks/aachen_10_0_0.png', 'train/masks/aachen_10_0_417.png', 'val/images/vienna_3_0_0.png', 'val/masks/vienna_3_0_0.png']
local copy: /Users/khoocheekuang/.clearml/cache/storage_manager/datasets/ds_2e2e911c2f864f6ca321be754f8f21c7
Generating SHA2 hash for 6 files
100%|██████████| 6/6 [00:00<00:00, 8165.42it/s]
Hash generation completed
2026-11-23 22:17:58,540 - clearml.Task - ERROR - Action failed <400/110: tasks.add_or_update_artifacts/v2.10 (Invalid task status: expected=(created, queued, in_progress), status=completed)> (task=2e2e911c2f864f6ca321be754f8f21c7, ...
still the same files: 6
```

**How to read it:**
- `list_files()` answered from the Dataset's **record**: no download. Your test-set leak check (`make_test_set --against <id>`) uses exactly this,
  so it runs in seconds (`src/data/scenes.py:42-46`).
- `get_local_copy()` gave a folder in `~/.clearml/cache`. On Kaggle the same call fetches `oem-416` once per session.
- `add_files` on a finalized Dataset: the **server** refused (`status=completed`, it only accepts changes while
  `created / queued / in_progress`). Note that the library **logged an ERROR and carried on**: there was no Python
  exception. The last line proves nothing changed. Lesson: read ClearML's log lines, not only exceptions.

### In the web page

**Datasets** (left menu) → `mini-road`: the version, its 6 files, and the size. Your real `oem-416` is there too.

### Same thing in your code

| | Lesson 5 | Your code |
|---|---|---|
| Create, upload, freeze | the 4 calls | `src/data/upload.py:29-34`, identical, plus `--parent` for a new version |
| Get by id | `Dataset.get(id).get_local_copy()` | `resolve_root` in `src/data/tiles.py:46-49` (every train and gate step) |
| List files only | `list_files()` | `dataset_files` in `src/data/scenes.py:42-46` (the test-set leak check) |
| Where the id comes from | `sys.argv[1]` | `--param data.clearml_dataset_id=<id>` when launching the pipeline |

**Why a Dataset id and not a folder path?** A path on your Mac means nothing on Kaggle, and a folder can change
silently. A finalized id is the same files everywhere, for ever.

**Check your understanding.** *Two train Tasks report the same `data.clearml_dataset_id`. Did they train on
identical files?*
Answer: **yes.** A finalized Dataset cannot change, so one id is one set of files. (Your `train.py` still records the
sha256 of each split in Hyperparameters → Run, as a second check.)

**Break it:** run `lesson_5_read.py` with a made-up id such as `0000`. Expect an error saying the dataset could not
be found.

---

## Lesson 6: queue and agent, someone else runs it

### The one idea

Until now **you** ran every script. In this lesson an **agent** does:

```
YOU (terminal 1)
  1 make a base Task (the template)  ──> server: Task c0778ae3 "lesson 6: base"   (draft)
  2 clone it, set epochs = 2         ──> server: Task 8538b995                    (draft, epochs 2)
  3 enqueue the clone on "learn"     ──> server: queue "learn" = [8538b995]
                                                        │
AGENT (terminal 2: clearml-agent daemon --queue learn)  ▼
  4 pulls 8538b995, sets up Python, runs lesson_6_job.py
  5 console + results            ──> server: status in_progress -> completed
```

New words:
- **Queue**: a named list of Tasks waiting to run, stored on the server (`learn` here, `kaggle` in your project).
- **Agent** (`clearml-agent daemon --queue <name>`): a program that waits on a queue, takes the next Task, recreates
  its environment (code + packages) and runs it, then waits for the next.
- **Base Task**: a Task used only as a template to clone. It never needs to have run successfully.

> **In layman's terms:** you pin a copied, edited recipe on the job board under "learn". The baker who watches the
> "learn" board takes it, gets the ingredients, bakes, and pins a note saying it is done.

### The job the agent runs: `docs/learn_clearml/lesson_6_job.py`

```python
import sys

from clearml import Task

task = Task.init(project_name="learn-clearml", task_name="lesson 6: job")
settings = task.connect({"epochs": 5}, name="Settings")
print("running locally?", Task.running_locally())        # False when an agent runs it
print("python:", sys.executable)
for epoch in range(int(settings["epochs"])):
    print("epoch", epoch)
```

The code says 5 epochs. Watch for how many it runs.

### Base Task, clone, queue: `docs/learn_clearml/lesson_6_enqueue.py`

```python
from clearml import Task

base = Task.create(project_name="learn-clearml", task_name="lesson 6: base",
                   script="docs/learn_clearml/lesson_6_job.py",
                   force_single_script_file=True,     # store the script itself: no git needed (it is not committed)
                   add_task_init_call=False,          # the script already calls Task.init
                   packages=["clearml"])
print("base task:", base.id, "status:", base.status)

clone = Task.clone(source_task=base, name="lesson 6: clone, 2 epochs")
clone.set_parameter("Settings/epochs", 2)
Task.enqueue(clone, queue_name="learn")
print("enqueued:", clone.id, "-> queue 'learn'")
```

**Why `Task.create(..., force_single_script_file=True)`?** Lesson 1 showed that a Task normally stores *repo + commit
+ diff*, and that a new, uncommitted file is not in the diff. An agent would clone the repo and not find
`lesson_6_job.py`. This option stores **the script's own text** in the Task instead, so the lesson works without a
commit. Your project does the normal thing: **commit and push**, then register base Tasks by running the scripts
(`GUIDE.md` 2.4, rule 1).

### Start the agent (a second terminal), then enqueue

```bash
# terminal 2: an agent on the practice queue, using the project's existing Python (no new environment)
CLEARML_AGENT_SKIP_PIP_VENV_INSTALL=$PWD/.venv/bin/python clearml-agent daemon --queue learn --create-queue --foreground
# terminal 1
.venv/bin/python docs/learn_clearml/lesson_6_enqueue.py
```

`--create-queue` makes the queue `learn` if it does not exist. `CLEARML_AGENT_SKIP_PIP_VENV_INSTALL` tells the agent
to run the Task with that Python instead of building a fresh virtual environment (Kaggle uses the same trick for its
CUDA torch). For this guide the agent was installed in a throwaway environment (`pip install clearml-agent`, version
4.0.17), not in the project.

> **Warning, seen here:** even with that variable the agent **adjusted pip in the project's `.venv`**: its config pins
> `pip >=23,<26` for Python 3.12, so it replaced pip 26.2.1 with 25.3 (every other package was already satisfied).
> It was put back afterwards with `.venv/bin/python -m pip install "pip==26.2.1"`. If you run an agent on your own
> environment, check `pip --version` afterwards.

### Output of the enqueue script *(run here)*

```
base task: c0778ae3670b4219a866fec17c8e1269 status: created
enqueued: 8538b99502954137947e7a34aa70451b -> queue 'learn'
```

### What happened next *(watched from a third script, here)*

```
   0 s  status: in_progress
  18 s  status: completed
```

The agent picked the clone up within the first poll and finished in about 18 seconds.

### The clone's console, as the agent ran it *(run here, trimmed to the lines that matter)*

The full console is long: the agent prints its whole configuration and installs the packages. These are the key
lines, in order:

```
task 8538b99502954137947e7a34aa70451b pulled from 7213a47d6ce14d9382b11a022d0dca88 by worker RAiDs-MacBook-Pro.local:0
...
Executing task id [8538b99502954137947e7a34aa70451b]:
repository =
entry_point = lesson_6_job.py
...
Python interpreter /Users/khoocheekuang/Desktop/chisel_new/chisel_training_pipeline/.venv/bin/python is set from environment var
...
Successfully installed pip-25.3
Requirement already satisfied: clearml in /Users/khoocheekuang/Desktop/chisel_new/chisel_training_pipeline/.venv/lib/python3.12/site-packages ... (2.1.12)
...
Environment setup completed successfully
Starting Task Execution:
...
running locally? False
python: /Users/khoocheekuang/Desktop/chisel_new/chisel_training_pipeline/.venv/bin/python
epoch 0
epoch 1
```

and read back afterwards:

```
Settings/epochs on the clone: 2 | status: completed
```

**How to read it:**
- `pulled from 7213a47d... by worker RAiDs-MacBook-Pro.local:0`: the queue's id and the agent's name.
- `repository =` is empty: the script came from the Task itself (`force_single_script_file`), not from git.
- `running locally? False`: the same `Task.init` line, but now **inside an agent**, so it attached to the existing
  Task `8538b995` instead of creating one.
- **`epoch 0`, `epoch 1`: two epochs, although the code says 5.** `task.connect` returned the clone's edited value.
  That is lesson 3's "on an agent: returns the edited values", now seen happening.

### In the web page

- **Workers & Queues** (left menu): while the agent ran, the worker `RAiDs-MacBook-Pro.local:0` and the queue
  `learn`. After it was stopped the worker disappears from the list (checked here: the worker list was empty).
- The clone `lesson 6: clone, 2 epochs` → **Info**: *worker* is the agent, not "local".

### Same thing in your code

| | Lesson 6 | Your project |
|---|---|---|
| Base Task | `Task.create(..., force_single_script_file=True)` | run `python -m src.training.train` once, no arguments, after pushing (`GUIDE.md` 2.4) |
| Clone + edit + enqueue | `Task.clone`, `set_parameter`, `Task.enqueue` | the pipeline does it for every step (`PipelineController.add_step`, lesson 7) |
| Agent | on your Mac, queue `learn` | on Kaggle, queue `kaggle` (`kaggle/start_agent.py`) |
| "Send *this* run to a queue" | — | `clearml.execute_remotely=true`: `task.execute_remotely(queue_name=...)` (`clearml_utils.py:232-233`) |

**Why an agent and not "ssh into Kaggle and run the script"?** The Task already holds everything needed to recreate
the run (code version, packages, settings). Any machine running an agent can do the work, and many runs can wait in
the queue for one GPU.

**Check your understanding.** *Your Kaggle agent is not running and you launch the pipeline. What happens?*
Answer: the steps sit in the queue `kaggle` with status *Pending* until an agent listens on that queue. Nothing fails;
nothing runs. That is why the first thing to check when a pipeline "hangs" is Workers & Queues.

**Break it:** enqueue the clone again on a queue nobody watches: `Task.enqueue(Task.clone(source_task=base),
queue_name="nobody")`. Predict: does ClearML refuse because the queue does not exist, or accept it and wait for
ever? Clean up in the web page afterwards.

---

## Lesson 7: pipeline, runs in order, and a gate can stop it

### The one idea

A **PipelineController** is a small program that creates Tasks **in order**: it clones each step's base Task,
writes its parameter overrides, sends it to a queue, waits, and only then starts the steps that depend on it. If a
step **fails** (its script exits with a non-zero code), the steps after it are **never created**.

```
pipeline controller (your Mac, start_locally)
  │
  ├─ step "gate":  clone of "lesson 7: gate base", Settings/road_share = <value>
  │                ──> queue learn ──> agent runs it
  │                     exit 0: go on          exit 2: step failed, pipeline failed, STOP
  │                        │
  └─ step "train": clone of "lesson 7: train base", created only after "gate" completed
                   ──> queue learn ──> agent runs it
```

A **gate** is just a step whose job is to say no: it checks something and exits with code 2 if it is not fine.

> **In layman's terms:** a production line with an inspector at the start. If the inspector rejects the batch, the
> line stops and the expensive machines never switch on.

### The two steps

`docs/learn_clearml/lesson_7_gate.py`:

```python
import sys

from clearml import Task

task = Task.init(project_name="learn-clearml", task_name="lesson 7: gate")
s = task.connect({"road_share": 0.07, "min_share": 0.01}, name="Settings")
share, need = float(s["road_share"]), float(s["min_share"])
print(f"road covers {share:.1%} of the pixels, the gate needs at least {need:.1%}")
if share < need:
    print("GATE FAILED")
    sys.exit(2)                                          # non-zero: ClearML marks the step failed
print("gate passed")
```

`docs/learn_clearml/lesson_7_train.py`:

```python
from clearml import Task

task = Task.init(project_name="learn-clearml", task_name="lesson 7: train")
s = task.connect({"epochs": 2}, name="Settings")
for epoch in range(int(s["epochs"])):
    print("training epoch", epoch)
```

### The pipeline: `docs/learn_clearml/lesson_7_pipeline.py`

```python
import sys

from clearml import PipelineController, Task


def base(name: str, script: str) -> str:
    """Register a base task from a script (in your project: python -m src.gates.<gate>, once)."""
    return Task.create(project_name="learn-clearml", task_name=name, script=script, force_single_script_file=True,
                       add_task_init_call=False, packages=["clearml"]).id


share = sys.argv[1] if len(sys.argv) > 1 else "0.07"
pipe = PipelineController(name="lesson 7 pipeline", project="learn-clearml", version="1.0.0")
pipe.add_step(name="gate", base_task_id=base("lesson 7: gate base", "docs/learn_clearml/lesson_7_gate.py"),
              execution_queue="learn", parameter_override={"Settings/road_share": share})
pipe.add_step(name="train", parents=["gate"],
              base_task_id=base("lesson 7: train base", "docs/learn_clearml/lesson_7_train.py"),
              execution_queue="learn")
pipe.start_locally()                 # the controller runs here; each step is cloned and sent to the queue "learn"
print("pipeline done")
```

The agent from lesson 6 was still listening on `learn`. The pipeline was run twice.

### Run 1: `lesson_7_pipeline.py 0.07` (road covers 7 %, like your `oem_416`) *(run here)*

```
ClearML Task: created new task id=9c40f90cd5854d198917e66d7f86e673
ClearML results page: https://app.clear.ml/projects/621c4e794acf44e9849a780b9e78c860/tasks/9c40f90cd5854d198917e66d7f86e673/output/log
ClearML pipeline page: https://app.clear.ml/pipelines/621c4e794acf44e9849a780b9e78c860/experiments/9c40f90cd5854d198917e66d7f86e673
Launching the next 1 steps
Launching step [gate]
Launching step: gate
Parameters:
{'Settings/road_share': '0.07'}
Configurations:
{}
Overrides:
{}
Launching the next 1 steps
Launching step [train]
Launching step: train
Parameters:
None
Configurations:
{}
Overrides:
{}
Launching the next 0 steps
pipeline done
```

### Run 2: `lesson_7_pipeline.py 0.005` (road covers 0.5 %) *(run here)*

```
ClearML Task: created new task id=8617ebe277504f128569841f3127ecdf
ClearML results page: https://app.clear.ml/projects/621c4e794acf44e9849a780b9e78c860/tasks/8617ebe277504f128569841f3127ecdf/output/log
ClearML pipeline page: https://app.clear.ml/pipelines/621c4e794acf44e9849a780b9e78c860/experiments/8617ebe277504f128569841f3127ecdf
Launching the next 1 steps
Launching step [gate]
Launching step: gate
Parameters:
{'Settings/road_share': '0.005'}
Configurations:
{}
Overrides:
{}
Launching the next 0 steps
Setting pipeline controller Task as failed (due to failed steps) !
pipeline done
```

### What each step did *(read back from the server here)*

```
pipeline run 9c40f90c  status: completed
  step gate   status: completed
      | road covers 7.0% of the pixels, the gate needs at least 1.0%
      | gate passed
  step train  status: completed
      | training epoch 0
      | training epoch 1
pipeline run 8617ebe2  status: failed
  step gate   status: failed
      | road covers 0.5% of the pixels, the gate needs at least 1.0%
      | GATE FAILED
      | Process failed, exit code 2
```

**How to read it:**

| | Run 1 (0.07) | Run 2 (0.005) |
|---|---|---|
| Gate's check | 7.0 % >= 1.0 %: pass | 0.5 % < 1.0 %: fail, `sys.exit(2)` |
| Gate step status | completed | failed (`Process failed, exit code 2`, written by the agent) |
| `train` step | created, ran 2 epochs | **never created** ("Launching the next 0 steps") |
| Pipeline status | completed | failed |
| Edge case: `road_share = 0.01` | 0.01 < 0.01 is false: **passes** (the rule is "at least") | — |

- `parameter_override={"Settings/road_share": share}` is lesson 3's `set_parameter`, done by the controller on the
  clone. The step's `task.connect` returned it (the printed `7.0%` and `0.5%`).
- The steps' Tasks live in a hidden sub-project `learn-clearml/.pipelines/lesson 7 pipeline`, each with the
  controller as its **parent**.

### In the web page

**Pipelines** (left menu) → `lesson 7 pipeline`: two runs. Run 1 shows `gate → train`, both green. Run 2 shows
`gate` red and `train` grey (never ran). Click a step to see its console.

### Same thing in your code

| | Lesson 7 | Your code |
|---|---|---|
| The controller | `PipelineController(name, project, version)` | `src/orchestration/pipeline.py:118` |
| One step | `add_step(name, base_task_id, parents, execution_queue, parameter_override)` | `pipeline.py:121`, the arguments built by `plan()` (lines 63-95) |
| The order | `parents=["gate"]` | every `train_<class>` has the 4 gates as parents; `serve_gate_post` has all trains |
| The gate's "no" | `sys.exit(2)` | `fail_gate` (`clearml_utils.py:110-115`): `task.mark_failed(...)` with a readable reason, then `sys.exit(2)` |
| Start | `start_locally()` (controller here, steps on a queue) | `--local` → `pipe.start_locally(...)`; otherwise `pipe.start(queue="services")` (`pipeline.py:209-212`) |
| Base Tasks | `Task.create` every run (simple, for the lesson) | registered **once**, found by name, the newest by creation time (`newest_base_task_id`, lines 102-111) |

**Why exit code 2 and not "raise an exception"?** Any non-zero exit fails the step. Your project uses **2**
specifically so you can tell "a gate said no" (2) from "the code crashed" (1, a Python traceback) in the step's
console.

**Check your understanding.** *In your real pipeline, `domain_check` fails. Which steps run?*
Answer: the other two gates still run (they have no parent, so they started at the same time), but **no**
`train_<class>` step and no `serve_gate_post` is created: every train step has all three gates as parents.

**Break it:** set `min_share` to `0.07` with a `parameter_override` of `"Settings/min_share": "0.07"` and run with
`0.07`. Predict before running: 0.07 < 0.07 is false, so it **passes**. Then try `0.0699`.

---

## Lesson 8: find it all in your own code

### The one idea

Your project uses exactly the calls of lessons 1 to 7, plus Hydra and Lightning around them. This script finds every
ClearML call in eight of your files and names the lesson it comes from (it skips comments and docstrings).

### The script: `docs/learn_clearml/lesson_8_map.py` (abridged here)

```python
LESSONS = [                                   # (pattern in the code, lesson number, what it is)
    (r"Task\.init\(", 1, "record a run"),
    (r"execute_remotely\(", 6, "send this run to a queue"),
    (r"report_scalar\(|report_single_value\(|...|get_logger\(", 2, "send numbers / pictures"),
    (r"\.connect\(|connect_configuration\(|update_parameters\(", 3, "settings"),
    (r"upload_artifact\(|\.artifacts\[|StorageManager", 4, "files"),
    (r"ClearMLDataset\.get\(|Dataset\.create\(|Dataset\.get\(|list_files\(", 5, "data"),
    (r"PipelineController\(|add_step\(|mark_failed\(|sys\.exit\(|Task\.get_tasks\(", 7, "pipelines and gates"),
]
```

Run: `.venv/bin/python docs/learn_clearml/lesson_8_map.py | sort -k1,2 -s`

### Output *(run here, after the readability pass: 30 lines)*

```
lesson 1  src/common/clearml_utils.py:172  record a run             return Task.init(project_name=c.project, task_name=c.task_name, task_t
lesson 2  src/common/clearml_utils.py:71   send numbers / pictures  self.logger = task.get_logger() if task is not None else None
lesson 2  src/common/clearml_utils.py:76   send numbers / pictures  self.logger.report_scalar(title, series, float(value), iteration)
lesson 2  src/common/clearml_utils.py:82   send numbers / pictures  self.logger.report_single_value(name, float(value))
lesson 2  src/common/clearml_utils.py:86   send numbers / pictures  self.logger.report_histogram(title, series, values=values, iteration=i
lesson 2  src/common/clearml_utils.py:90   send numbers / pictures  self.logger.report_table(title, series, iteration=iteration, table_plo
lesson 2  src/training/logger.py:19   send numbers / pictures  self._task, self._log = task, task.get_logger()
lesson 2  src/training/logger.py:45   send numbers / pictures  self._log.report_scalar(title, series, float(value), epoch)
lesson 2  src/training/logger.py:47   send numbers / pictures  self._log.report_scalar(UNGROUPED_TITLE, key, float(value), epoch)
lesson 2  src/training/logger.py:50   send numbers / pictures  def report_image(self, title, series, image, iteration):
lesson 2  src/training/logger.py:51   send numbers / pictures  self._log.report_image(title, series, iteration=iteration, image=image
lesson 3  src/common/clearml_utils.py:96   settings                 self.task.update_parameters({f"{section}/{key}": _fmt(value) for key, 
lesson 3  src/common/clearml_utils.py:197  settings                 returned = {key: _fmt(value) for key, value in task.connect(current, n
lesson 3  src/common/clearml_utils.py:210  settings                 task.connect_configuration(final, name="resolved_config",
lesson 4  src/training/train.py:63   files                    from clearml import StorageManager
lesson 4  src/training/train.py:65   files                    return StorageManager.get_local_copy(str(path_or_url))
lesson 4  src/training/train.py:74   files                    task.upload_artifact(name, artifact_object=str(path))
lesson 4  src/gates/serve_gate.py:60   files                    shutil.copy(t.artifacts[onnx].get_local_copy(), workdir / f"{cls}.onnx
lesson 4  src/gates/serve_gate.py:61   files                    shutil.copy(t.artifacts["onnx_meta"].get_local_copy(), workdir / f"{cl
lesson 4  src/gates/serve_gate.py:102  files                    task.upload_artifact("serve_gate", artifact_object=res)
lesson 5  src/data/tiles.py:49   data                     return Path(ClearMLDataset.get(dataset_id=dataset_id).get_local_copy()
lesson 5  src/data/upload.py:29   data                     dataset = Dataset.create(dataset_project=a.project, dataset_name=a.nam
lesson 5  src/data/scenes.py:46   data                     return list(Dataset.get(dataset_id=dataset_id).list_files())
lesson 6  src/common/clearml_utils.py:233  send this run to a queue task.execute_remotely(queue_name=c.queue, clone=c.clone_on_remote, exi
lesson 7  src/common/clearml_utils.py:113  pipelines and gates      task.mark_failed(status_reason=reason, status_message=message[:STATUS_
lesson 7  src/common/clearml_utils.py:115  pipelines and gates      sys.exit(GATE_FAILED_EXIT_CODE)
lesson 7  src/orchestration/pipeline.py:109  pipelines and gates      if not (tasks := Task.get_tasks(project_name=project, task_name=f"^{na
lesson 7  src/orchestration/pipeline.py:118  pipelines and gates      pipe = PipelineController(name=c.name, project=c.project, version=c.ve
lesson 7  src/orchestration/pipeline.py:121  pipelines and gates      pipe.add_step(**step, base_task_id=newest_base_task_id(project, name))
lesson 7  src/gates/serve_gate.py:53   pipelines and gates      for t in Task.get_tasks(tags=[tag], task_filter={"page_size": 50}):
```

**How to read it:** 30 ClearML calls in your project, and every one is a lesson you have now run.

- **Lesson 2 is the biggest group (10):** your code wraps the logger twice. `Reporter` (`clearml_utils.py:65-96`) is
  for your own numbers (sweep, gates) and does nothing when ClearML is off; `ClearMLLogger` (`logger.py`) plugs the
  same calls into Lightning, so `self.log("val/iou", ...)` in `module.py` ends up as `report_scalar("val", "iou")`.
- **Lesson 3 has two calls you have not seen:** `connect_configuration` stores the whole final config as one block
  (Configuration → `resolved_config`), and `update_parameters` writes display-only sections (`Resolved`, `Run`).
  Neither is read back, so neither changes a run; only `Overrides` (the `connect` on line 197) does.
- **Lesson 6 appears only once**, and only behind a config flag (`clearml.execute_remotely`): in the pipeline the
  agent already runs the step, so the code never needs to send itself anywhere.

### Your `train.py`, top to bottom, in lesson numbers

| Line(s) | What happens | Lesson |
|---|---|---|
| `train.py:294` → `clearml_utils.py:172` | `Task.init`: the run is recorded (new Task on your Mac; the existing clone on an agent) | 1 |
| `clearml_utils.py:197-202` | `connect` the `Overrides`; on an agent, the pipeline's edits come back and Hydra is recomposed | 3 |
| `train.py:300` → `tiles.py:49` | `Dataset.get(id).get_local_copy()`: the data | 5 |
| `train.py:307` | `upload_artifact`: `resolved_config`, `hydra_snapshot`, `run_config` | 4 |
| `train.py:188, 162` | Lightning trains; `ClearMLLogger` sends every `val/*` and `train/*` curve | 2 |
| `train.py:330, 171` | `report_single_value`: `best_val_iou`, `sweep_best_*` | 2 |
| `train.py:280, 180` | `upload_artifact`: `onnx`, `onnx_shrunk`, `onnx_meta`, `best_checkpoint`, `metadata` | 4 |
| a gate's `fail_gate` | `mark_failed` + `sys.exit(2)`: the pipeline stops | 7 |
| `pipeline.py:118-121` | the steps, clones of base Tasks, sent to the queue `kaggle` | 6, 7 |

**Check your understanding.** *Without looking: which single line of `clearml_utils.py` is the reason a pipeline
can train road with `data=oem_road` when the base Task was registered with `data=loveda`?*
Answer: line 197, `task.connect(current, name="Overrides")` (lesson 3), with lines 200-201 recomposing Hydra from what
it returned.

---

## What to read next

You have now run every ClearML idea your project uses. Read these again, in this order; they should now read as
"lessons 1-7 plus Hydra":

1. `CONFIG_TO_TRAIN.md`: Hydra on its own (what `recompose` rebuilds).
2. `CLEARML_HOW_IT_WORKS.md`: your project on ClearML, section by section.
3. `PIPELINE_START_TO_END.md`: one road crop through everything. Its Stages B, D, E, I-J and K are lessons 5, 7, 3,
   4 and 4.

## What these lessons left on your ClearML server

| Where | What | Safe to delete? |
|---|---|---|
| project `learn-clearml` | lessons 1-4 and 6 Tasks, the lesson 3 clone `d0fe...` (still a draft), the lesson 6 base `c0778ae3` and clone `8538b995`, four lesson 7 base Tasks | yes: archive or delete the project in the web page |
| Datasets → `learn-clearml` | `mini-road` (`2e2e911c...`, 1.24 KiB) | yes |
| Pipelines → `lesson 7 pipeline` | two runs (`9c40f90c`, `8617ebe2`) | yes |
| Workers & Queues | the queue `learn` (empty). The agent was stopped; no worker is left | the queue can stay or be deleted |

Nothing was created in `chisel-segmentation`, and nothing was sent to the queue `kaggle`.

## Summarise it yourself

Write one line per lesson from memory, then compare with the table at the top. If one line will not come, re-run
that lesson's script: each takes under a minute.
