"""Launch the ClearML pipeline that trains ONE MODEL PER CLASS (production serves one model per class).

    domain_check ───┐   (train <-> production images)
    label_check ────┤   (train <-> val)
    leakage_check ──┼─> all gates ───┬─> train_<class> ─┐   (train/val scenes <-> frozen test set)
    serve_gate_pre ─┘                │        ...       ├─> serve_gate_post
                                     └─> train_<class> ─┘
    pre: untrained models of the configured architectures; post: the real exported ONNX models, all together

  python -m src.orchestration.pipeline --dry-run          # print the steps and their overrides, touch nothing
  python -m src.orchestration.pipeline --local --queue kaggle --param data.clearml_dataset_id=<id> \\
      --train-param train.epochs=2 --train-param train.batch_size=4
  python -m src.orchestration.pipeline --local --classes road,water ...   # some classes (the gates check only those)

What main() does, in order:
  1. Read the pipeline YAML (pipeline/pipeline.yaml by default) and apply the --queue and --param flags to it.
  2. Optionally (--prod-dir): check on THIS machine how different production images look from the training data.
  3. Refuse to start without the dataset ids (the test set id is checked even for --dry-run).
  4. --dry-run: print the steps. Otherwise: create the pipeline in ClearML and start it.

Words used below:
  step             one Task of the pipeline: a CLONE of a base Task, with some "Overrides/<key>" changed
  base Task        the template a step clones, found in the ClearML project by name (registered once, by hand)
  parameter_override   the "Overrides/<key>" values written onto a step's clone (see src/common/clearml_utils.py)
  controller       the small program that creates the steps in order and waits for them (PipelineController)

PipelineController -> add_step (one per step) -> start. A step that exits non-zero (gates use 2) fails, and its
children are never created.
"""
from __future__ import annotations

import argparse

from omegaconf import OmegaConf

GATES = ["domain_check", "label_check", "leakage_check", "serve_gate_pre"]   # every train step waits for all four
GATE_FAILED_EXIT_CODE = 2                    # as in src/common/clearml_utils.fail_gate
DEFAULT_CHECK_DATA = "loveda"                # data config of the gates when the YAML has no `check_data`

# command-line flag -> (section of the pipeline YAML it adds to, which steps get it)
PARAM_FLAGS = [("param", "params", "every step"),
               ("train-param", "train_params", "the train steps"),
               ("serve-param", "serve_params", "the serve gates"),
               ("leakage-param", "leakage_params", "the leakage gate")]


# ---------------------------------------------------------------------------------------------------------------------
# The plan: the pipeline as plain data (no ClearML, so --dry-run and the tests can use it)
# ---------------------------------------------------------------------------------------------------------------------

def overrides(*param_dicts) -> dict:
    """The "Overrides/<key>" fields to write onto a step's clone, from one or more {key: value} dicts.
    {"architecture": "unet"} -> {"Overrides/architecture": "unet"}. A bool becomes "true"/"false" (Hydra's
    spelling), and a None value is left out (no override at all)."""
    fields = {}
    for params in param_dicts:
        for key, value in params.items():
            if value is not None:
                fields[f"Overrides/{key}"] = str(value).lower() if isinstance(value, bool) else str(value)
    return fields


def plan(c, classes: list[str] | None = None) -> list[dict]:
    """The pipeline as plain data: one dict of add_step() arguments per step, in dependency order.

    `c` is the pipeline YAML. `classes` limits the run to some of its classes (None = all of them): the train steps
    and the serve gates then cover only those."""
    names = classes or list(c.classes)
    if unknown := [n for n in names if n not in c.classes]:
        raise SystemExit(f"unknown classes {unknown}; pipeline.yaml has {list(c.classes)}")
    # what serve_gate_pre exports untrained: "road=unet:resnet34_imagenet,water=..."
    serve_spec = ",".join(f"{n}={c.classes[n].architecture}:{c.classes[n].encoder}" for n in names)
    check_data = c.get("check_data", DEFAULT_CHECK_DATA)

    def step(name, kind, parents=(), extra=None):
        """One step: clone of the base Task of `kind`, sent to its queue, with c.params + `extra` as Overrides."""
        return {"name": name, "parents": list(parents), "base_task_project": c.project,
                "base_task_name": c.steps[kind].task, "execution_queue": c.steps[kind].queue,
                "parameter_override": overrides(c.params, extra or {})}

    def train_step(class_name):
        cls = c.classes[class_name]
        return step(f"train_{class_name}", "train", GATES,
                    {**c.train_params, "data": cls.get("data", class_name), "architecture": cls.architecture,
                     "encoder": cls.encoder, "loss": cls.get("loss")})

    trains = [train_step(n) for n in names]
    return [step("domain_check", "domain_check", extra={"data": check_data}),
            step("label_check", "label_check", extra={"data": check_data}),
            step("leakage_check", "leakage_check", extra={**c.get("leakage_params", {}), "data": check_data}),
            step("serve_gate_pre", "serve_gate",
                 extra={**c.serve_params, "serve.source": "random", "serve.spec": serve_spec}),
            *trains,
            step("serve_gate_post", "serve_gate", [t["name"] for t in trains],
                 {**c.serve_params, "serve.source": "tasks"})]


# ---------------------------------------------------------------------------------------------------------------------
# Building the pipeline in ClearML
# ---------------------------------------------------------------------------------------------------------------------

def newest_base_task_id(project: str, name: str) -> str:
    """The most recently CREATED non-archived task with this exact name, whatever its status.
    PipelineController's own lookup by name also returns archived tasks and skips `failed` ones, so after
    re-registering it can silently pick an old base task pinned to an old commit. Creation time, not last_update:
    stopping or editing an old base task bumps its last_update and made it look newest."""
    from clearml import Task

    if not (tasks := Task.get_tasks(project_name=project, task_name=f"^{name}$", allow_archived=False)):
        raise SystemExit(f"no non-archived base task named {name!r} in project {project!r}")
    return max(tasks, key=lambda t: t.data.created).id


def build(c, classes: list[str] | None = None):
    """A PipelineController with one add_step() per planned step. Nothing runs until .start()."""
    from clearml import PipelineController

    pipe = PipelineController(name=c.name, project=c.project, version=c.version, add_pipeline_tags=True)
    for step in plan(c, classes):
        project, name = step.pop("base_task_project"), step.pop("base_task_name")   # add_step takes the id, not these
        pipe.add_step(**step, base_task_id=newest_base_task_id(project, name))
    return pipe


# ---------------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pipeline/pipeline.yaml")
    ap.add_argument("--dry-run", action="store_true", help="print the steps and exit (no ClearML calls)")
    ap.add_argument("--local", action="store_true", help="run the controller in this process")
    ap.add_argument("--steps-local", action="store_true", help="with --local: also run the steps in this process")
    ap.add_argument("--queue", help="send every step to this queue instead of the ones in the config")
    ap.add_argument("--classes", help="comma separated subset of the classes in the config")
    ap.add_argument("--prod-dir",
                    help="folder of production images: before anything is created, check on THIS machine how "
                         "different they look from the training data (src/gates/production_shift.py). "
                         "Nothing is uploaded")
    ap.add_argument("--prod-root", default="data/oem_416",
                    help="the prepared training data on this machine, used for that check")
    ap.add_argument("--prod-max-shift", type=float, default=0.5,
                    help="a production score above this is flagged (and stops the launch with --prod-stop)")
    ap.add_argument("--prod-stop", action="store_true",
                    help="exit with code 2 instead of launching when the production score is above "
                         "--prod-max-shift")
    for flag, _, where in PARAM_FLAGS:
        ap.add_argument(f"--{flag}", action="append", default=[], metavar="KEY=VALUE", help=f"override on {where}")
    return ap.parse_args()


def load_pipeline_config(a):
    """The pipeline YAML, with --queue and every --param / --train-param / ... flag applied."""
    cfg = OmegaConf.load(a.config)
    if a.queue:
        for step in cfg.steps.values():
            step.queue = a.queue
    for flag, section, _ in PARAM_FLAGS:
        given = getattr(a, flag.replace("-", "_"))                          # ["key=value", ...]
        cfg[section] = OmegaConf.merge(cfg[section], dict(kv.split("=", 1) for kv in given))
    return cfg


def check_production_locally(a) -> None:
    """--prod-dir: compare production images with the training data on THIS machine (they never leave it).
    With --prod-stop, a score above --prod-max-shift stops the launch."""
    from ..gates.production_shift import run_check

    shift = run_check(a.prod_dir, root=a.prod_root, warn_above=a.prod_max_shift)["max_production_shift"]
    if a.prod_stop and shift > a.prod_max_shift:
        print(f"PRODUCTION SHIFT {shift:.2f} > {a.prod_max_shift}: not launching "
              "(leave out --prod-stop to launch anyway)")
        raise SystemExit(GATE_FAILED_EXIT_CODE)


def print_plan(cfg, classes) -> None:
    """--dry-run: one line per step (name, parents, base Task, queue), then its Overrides."""
    for s in plan(cfg, classes):
        parents = ", ".join(s["parents"]) or "-"
        print(f"{s['name']:18} after {parents:58} base={s['base_task_name']:14} queue={s['execution_queue']}")
        print(f"{'':18}    {s['parameter_override']}")


def main():
    a = parse_args()

    # 1. the pipeline YAML, with the command-line flags applied
    cfg = load_pipeline_config(a)
    chosen = a.classes.split(",") if a.classes else None

    # 2. optional: does production look like the training data? (local, before anything is created)
    if a.prod_dir:
        check_production_locally(a)

    # 3. the frozen test set is required even for --dry-run
    if "Overrides/data.clearml_test_dataset_id" not in overrides(cfg.params):
        raise SystemExit("data.clearml_test_dataset_id is not set: pass --param data.clearml_test_dataset_id=<id> "
                         "(the frozen test set made by python -m src.data.make_test_set --upload)")

    # 4. print, or create and start
    if a.dry_run:
        print_plan(cfg, chosen)
        return
    if "Overrides/data.clearml_dataset_id" not in overrides(cfg.params):
        raise SystemExit("data.clearml_dataset_id is not set: pass --param data.clearml_dataset_id=<id> "
                         "(the id printed by python -m src.data.upload)")
    pipe = build(cfg, chosen)
    if a.local:
        pipe.start_locally(run_pipeline_steps_locally=a.steps_local)
    else:
        pipe.start(queue=cfg.controller_queue)


if __name__ == "__main__":
    main()
