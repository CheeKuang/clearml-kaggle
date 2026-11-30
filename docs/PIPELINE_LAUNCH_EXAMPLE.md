# How pipeline.py runs: one launch, start to end

## 0. How to read this

This document follows **one launch** of `src/orchestration/pipeline.py`, from the command you type to the steps
ClearML would run. Every output block is marked *(run here)*: it was printed by a real run on 2026-11-26 against the
file on disk (233 lines) and `pipeline/pipeline.yaml`. Step 4 (a real launch) was **not** run, because it creates real
Tasks on the ClearML server.

**The running example.** Train only **road** and **water**, 2 epochs, batch size 4. The dataset id is made up:
`DS456` is the training dataset. A dry run never contacts ClearML, so it never checks that it exists.

```bash
python -m src.orchestration.pipeline --dry-run --classes road,water --queue kaggle \
  --param data.clearml_dataset_id=DS456 \
  --train-param train.epochs=2 --train-param train.batch_size=4
```

## 1. The whole picture

```
your laptop                                    ClearML server                    agent (Kaggle)
-----------                                    --------------                    --------------
1 CLI flags + pipeline.yaml -> cfg
2 safety checks (classes known? dataset id set?)
3 plan(cfg) -> list of 6 dicts (plain data)
     |
     +- --dry-run: print them, STOP (no ClearML)
     |
4 build(): for each dict, find base Task id -> (lookup by name)
           pipe.add_step(...)
  pipe.start() / start_locally()  ---------->  controller clones base Tasks,  ->  agent pulls clone
                                               writes Overrides/*, enqueues        from "kaggle" queue,
                                               in parent order                     runs it, exit 0 / 2
```

New words, one sentence each:

- **Base Task**: a template Task you registered once in ClearML. Each step is a *clone* of one.
- **Override**: a value written into the clone's `Overrides/<key>` field. The script reads it and passes it to Hydra.
- **Queue**: a named waiting line on the ClearML server.
- **Agent**: a program on some machine (here Kaggle) that watches a queue and runs whatever lands in it.
- **Controller**: the small program (`PipelineController`) that creates the clones in order and waits for each one.

> **In layman's terms:** the script is a head chef writing order tickets. `plan` writes the tickets and `--dry-run`
> reads them out loud. `start` hands them to the kitchen, and the cooks (agents) pick them up from the rail (queue).

## 2. Step 1: flags + YAML become `cfg`

*File: `src/orchestration/pipeline.py` lines 172-182, `load_pipeline_config`. It runs first in `main()`.*

- `--queue kaggle` overwrites `queue` on every entry under `steps:` in `pipeline/pipeline.yaml`.
- Each `--param k=v` is merged into `params:`, which every step gets.
- Each `--train-param k=v` is merged into `train_params:`, which only the train steps get.
  `--serve-param` works the same way for the serve gates.

**The example after step 1:**

```
cfg.params       = {data.clearml_dataset_id: DS456}
cfg.train_params = {preflight.enabled: false, train.epochs: 2, train.batch_size: 4}
every cfg.steps.*.queue = kaggle
```

## 3. Step 2: safety checks

*File: `pipeline.py` lines 73-74, which check the class names, and line 228, which checks the dataset id. The dataset id
is only checked for a real launch, not for `--dry-run`.*

Two of them broken on purpose, to show what you see:

*(run here)*

```
--- A: a real launch (no --dry-run) without a dataset id
data.clearml_dataset_id is not set: pass --param data.clearml_dataset_id=<id> (the id printed by python -m src.data.upload)
exit=1
--- B: wrong class (--classes road,river)
unknown classes ['river']; pipeline.yaml has ['building', 'road', 'water', 'vegetation']
exit=1
```

How to read it: both runs stopped before anything was created in ClearML. Exit code **1** means the script refused to
start. It is not a gate failing: gates exit with **2** (`GATE_FAILED_EXIT_CODE`, line 39).

## 4. Step 3: `plan()` turns `cfg` into 6 step dicts

*File: `pipeline.py` lines 67-112. Pure Python, no ClearML. That is why `--dry-run` and the tests can call it safely.*

- The **3 gates** have no parents (lines 101-104), so they run first and side by side: `domain_check`, `label_check`
  and `serve_gate_pre`.
- There is **1 train step per chosen class**, and each one lists all 3 gates as parents (lines 90-98, `GATES` on line 37).
- **`serve_gate_post`** lists every train step as a parent (lines 109-110).

`overrides()` (lines 53-64) makes three changes to every value:

- It adds `Overrides/` in front of the key.
- It turns a bool into `"true"` or `"false"`.
- It drops any value that is `None`.

On the same key, a later dict wins.

**Predict before you look:** how many lines will print, and what are the parents of `train_road`?

*(run here: the command in section 0, exit=0)*

```
domain_check       after -                                                          base=domain-check   queue=kaggle
                      {'Overrides/data.clearml_dataset_id': 'DS456', 'Overrides/data': 'loveda'}
label_check        after -                                                          base=label-check    queue=kaggle
                      {'Overrides/data.clearml_dataset_id': 'DS456', 'Overrides/data': 'loveda'}
serve_gate_pre     after -                                                          base=serve-gate     queue=kaggle
                      {'Overrides/data.clearml_dataset_id': 'DS456', 'Overrides/serve.memory_limit_gib': '8', 'Overrides/serve.source': 'random', 'Overrides/serve.spec': 'road=unet:resnet34_imagenet,water=unet:resnet34_imagenet'}
train_road         after domain_check, label_check, serve_gate_pre                  base=Unet-resnet34  queue=kaggle
                      {'Overrides/data.clearml_dataset_id': 'DS456', 'Overrides/preflight.enabled': 'false', 'Overrides/train.epochs': '2', 'Overrides/train.batch_size': '4', 'Overrides/data': 'road', 'Overrides/architecture': 'unet', 'Overrides/encoder': 'resnet34_imagenet', 'Overrides/loss': 'road'}
train_water        after domain_check, label_check, serve_gate_pre                  base=Unet-resnet34  queue=kaggle
                      {'Overrides/data.clearml_dataset_id': 'DS456', 'Overrides/preflight.enabled': 'false', 'Overrides/train.epochs': '2', 'Overrides/train.batch_size': '4', 'Overrides/data': 'water', 'Overrides/architecture': 'unet', 'Overrides/encoder': 'resnet34_imagenet', 'Overrides/loss': 'water'}
serve_gate_post    after train_road, train_water                                    base=serve-gate     queue=kaggle
                      {'Overrides/data.clearml_dataset_id': 'DS456', 'Overrides/serve.memory_limit_gib': '8', 'Overrides/serve.source': 'tasks'}
```

How to read it:

- It printed **6 steps**, and all go to `kaggle` because `--queue` overrode the config.
- `train_road` and `train_water` clone the **same** base Task (`Unet-resnet34`). Only their Overrides differ:
  `data` and `loss` are `road` or `water`.
- `serve_gate_pre` covers only road and water, because `--classes` narrowed it.
- The gates compare against `data: loveda` because `pipeline.yaml` has no `check_data`. `pipeline_oem.yaml` sets
  `check_data: oem`.

**Where each value comes from:**

| Value | Set where |
|---|---|
| `DS456`, epochs, batch size, queue | your command line |
| `architecture`, `encoder`, `loss` per class | config: `pipeline/pipeline.yaml`, `classes:` |
| `preflight.enabled: false`, `serve.memory_limit_gib: 16` | config: `train_params` and `serve_params` in the YAML (the dry-run output above was captured when it was 8; the pod's memory request is 16 GiB) |
| `data: loveda` on the gates | hardcoded default, `pipeline.py` line 41, used because the YAML has no `check_data` |
| `serve.source: random` / `tasks`, the list of 3 gates | hardcoded, `pipeline.py` lines 37, 104, 110 |

## 5. Step 4: without `--dry-run`, `build()` + `start()`

*File: `pipeline.py` lines 131-140 (`build`) and 228-233 (`main`). Not run here: it would create real Tasks.*

For each of the 6 dicts, `build()` asks ClearML for the newest non-archived base Task with that name, sorted by
**creation** time (lines 119-128). It then passes that Task's id to `add_step`.

- With `--local`, the controller runs in your terminal.
- Without `--local`, the controller itself is sent to the `services` queue (`controller_queue` in the YAML).

What you should expect to see in the ClearML UI:

1. The 3 gates appear and run side by side.
2. If any gate exits with 2, neither `train_*` step is created at all.
3. Otherwise `train_road` and `train_water` run.
4. `serve_gate_post` runs last and serves both exported ONNX models together.

After the pipeline: run `docker/serve_check.sh` on the trained ONNX files before you deploy
(`GATES_EXPLAINED.md`, section 3.3).

> **In layman's terms:** no ticket goes to the kitchen until every gate inspector has signed off. If one inspector says
> no, the main-course tickets are never printed.

## 6. Check your understanding

**Question.** You run the same command with `--classes water` only. How many steps print, and what is `serve.spec`?

**Answer.** 5 steps: 3 gates, `train_water` and `serve_gate_post`. `serve.spec` = `water=unet:resnet34_imagenet`
*(run here: 5 lines start a step name, and the spec is exactly that)*.

## 7. Try it (about 2 minutes)

1. Run the `--classes water` dry run and compare it with the answer above.
2. Break it on purpose: change `water`'s `loss:` in `pipeline/pipeline.yaml` to a made-up name and dry-run again.
   It still prints, because a dry run does not check that the loss config exists. The mistake would only show up on
   the agent, when Hydra tries to load that config. Put the YAML back afterwards.
