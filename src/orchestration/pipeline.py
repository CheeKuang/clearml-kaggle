"""Launch the ClearML pipeline that trains ONE MODEL PER CLASS (production serves one model per class).

    domain_check ───┐   (train <-> production images)
    label_check ────┼─> all gates ───┬─> train_<class> ─┐   (train <-> val)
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
  3. --dry-run: print the steps. Otherwise: refuse to start without the dataset id, create the pipeline in ClearML
     and start it.

Words used below:
  step             one Task of the pipeline: a CLONE of a base Task, with some "Overrides/<key>" changed
  base Task        the template a step clones, found in the ClearML project by name (registered once, by hand)
  parameter_override   the "Overrides/<key>" values written onto a step's clone (see src/common/clearml_utils.py)
  controller       the small program that creates the steps in order and waits for them (PipelineController)
  cfg              the pipeline YAML (an OmegaConf object), after the command-line flags are applied

PipelineController -> add_step (one per step) -> start. A step that exits non-zero (gates use 2) fails, and its
children are never created.
"""
from __future__ import annotations

import argparse

from omegaconf import OmegaConf

# every train step waits for all three
GATES = ["domain_check", "label_check", "serve_gate_pre"]
# as in src/common/clearml_utils.fail_gate
GATE_FAILED_EXIT_CODE = 2
# data config of the gates when the YAML has no `check_data`
DEFAULT_CHECK_DATA = "loveda"

# command-line flag -> (section of the pipeline YAML it adds to, which steps get it)
PARAM_FLAGS = [("param", "params", "every step"),
               ("train-param", "train_params", "the train steps"),
               ("serve-param", "serve_params", "the serve gates")]


# ---------------------------------------------------------------------------------------------------------------------
# The plan: the pipeline as plain data (no ClearML, so --dry-run and the tests can use it)
# ---------------------------------------------------------------------------------------------------------------------

def overrides(*param_dicts) -> dict:
    """The "Overrides/<key>" fields to write onto a step's clone, from one or more {key: value} dicts.
    {"architecture": "unet"} -> {"Overrides/architecture": "unet"}. A bool becomes "true"/"false" (Hydra's
    spelling), and a None value is left out (no override at all). A later dict wins on the same key."""
    fields = {}
    for params in param_dicts:
        for key, value in params.items():
            if value is None:
                continue
            text = str(value).lower() if isinstance(value, bool) else str(value)
            fields[f"Overrides/{key}"] = text
    return fields


def plan(cfg, classes: list[str] | None = None) -> list[dict]:
    """The pipeline as plain data: one dict of add_step() arguments per step, in dependency order.

    `cfg` is the pipeline YAML. `classes` limits the run to some of its classes (None = all of them): the train steps
    and the serve gates then cover only those."""
    names = classes or list(cfg.classes)
    if unknown := [name for name in names if name not in cfg.classes]:
        raise SystemExit(f"unknown classes {unknown}; pipeline.yaml has {list(cfg.classes)}")

    # what serve_gate_pre exports untrained: "road=unet:resnet34_imagenet,water=..."
    serve_spec = ",".join(f"{name}={cfg.classes[name].architecture}:{cfg.classes[name].encoder}" for name in names)
    check_data = cfg.get("check_data", DEFAULT_CHECK_DATA)

    def step(name, kind, parents=(), extra=None):
        """One step: a clone of the base Task of `kind`, sent to its queue, with cfg.params + `extra` as Overrides
        (`extra` wins on the same key)."""
        return {"name": name,
                "parents": list(parents),
                "base_task_project": cfg.project,
                "base_task_name": cfg.steps[kind].task,
                "execution_queue": cfg.steps[kind].queue,
                "parameter_override": overrides(cfg.params, extra or {})}

    def train_step(class_name):
        """train_<class>: waits for every gate; the class's data config, architecture, encoder and loss."""
        class_cfg = cfg.classes[class_name]
        return step(f"train_{class_name}", "train", parents=GATES,
                    extra={**cfg.train_params,
                           "data": class_cfg.get("data", class_name),
                           "architecture": class_cfg.architecture,
                           "encoder": class_cfg.encoder,
                           "loss": class_cfg.get("loss")})

    # the three gates (same names as GATES), no parents: they run first and side by side
    gates = [step("domain_check", "domain_check", extra={"data": check_data}),
             step("label_check", "label_check", extra={"data": check_data}),
             step("serve_gate_pre", "serve_gate",
                  extra={**cfg.serve_params, "serve.source": "random", "serve.spec": serve_spec})]

    trains = [train_step(name) for name in names]

    # the exported models of every train step, served together
    serve_gate_post = step("serve_gate_post", "serve_gate", parents=[train["name"] for train in trains],
                           extra={**cfg.serve_params, "serve.source": "tasks"})

    return [*gates, *trains, serve_gate_post]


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
    return max(tasks, key=lambda task: task.data.created).id


def build(cfg, classes: list[str] | None = None):
    """A PipelineController with one add_step() per planned step. Nothing runs until .start()."""
    from clearml import PipelineController

    pipe = PipelineController(name=cfg.name, project=cfg.project, version=cfg.version, add_pipeline_tags=True)
    for step in plan(cfg, classes):
        # add_step takes the base Task's id, not its project and name
        project, name = step.pop("base_task_project"), step.pop("base_task_name")
        pipe.add_step(**step, base_task_id=newest_base_task_id(project, name))
    return pipe


# ---------------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="pipeline/pipeline.yaml")
    parser.add_argument("--dry-run", action="store_true", help="print the steps and exit (no ClearML calls)")
    parser.add_argument("--local", action="store_true", help="run the controller in this process")
    parser.add_argument("--steps-local", action="store_true", help="with --local: also run the steps in this process")
    parser.add_argument("--queue", help="send every step to this queue instead of the ones in the config")
    parser.add_argument("--classes", help="comma separated subset of the classes in the config")
    parser.add_argument("--prod-dir",
                        help="folder of production images: before anything is created, check on THIS machine how "
                             "different they look from the training data (src/gates/production_shift.py). "
                             "Nothing is uploaded")
    parser.add_argument("--prod-root", default="data/oem_416",
                        help="the prepared training data on this machine, used for that check")
    parser.add_argument("--prod-max-shift", type=float, default=0.5,
                        help="a production score above this is flagged (and stops the launch with --prod-stop)")
    parser.add_argument("--prod-stop", action="store_true",
                        help="exit with code 2 instead of launching when the production score is above "
                             "--prod-max-shift")
    for flag, _, where in PARAM_FLAGS:
        parser.add_argument(f"--{flag}", action="append", default=[], metavar="KEY=VALUE",
                            help=f"override on {where}")
    return parser.parse_args()


def load_pipeline_config(args):
    """The pipeline YAML, with --queue and every --param / --train-param / ... flag applied."""
    cfg = OmegaConf.load(args.config)
    if args.queue:
        for step in cfg.steps.values():
            step.queue = args.queue
    for flag, section, _ in PARAM_FLAGS:
        # ["key=value", ...] -> {"key": "value", ...}; only the first "=" splits, so a value may contain "="
        given = getattr(args, flag.replace("-", "_"))
        cfg[section] = OmegaConf.merge(cfg[section], dict(pair.split("=", 1) for pair in given))
    return cfg


def check_production_locally(args) -> None:
    """--prod-dir: compare production images with the training data on THIS machine (they never leave it).
    With --prod-stop, a score above --prod-max-shift stops the launch."""
    from ..gates.production_shift import run_check

    result = run_check(args.prod_dir, root=args.prod_root, warn_above=args.prod_max_shift)
    shift = result["max_production_shift"]
    if args.prod_stop and shift > args.prod_max_shift:
        print(f"PRODUCTION SHIFT {shift:.2f} > {args.prod_max_shift}: not launching "
              "(leave out --prod-stop to launch anyway)")
        raise SystemExit(GATE_FAILED_EXIT_CODE)


def require_param(cfg, key: str, where_from: str) -> None:
    """Stop unless `key` is set (not missing, not null) in the params that every step gets."""
    if f"Overrides/{key}" not in overrides(cfg.params):
        raise SystemExit(f"{key} is not set: pass --param {key}=<id> ({where_from})")


def print_plan(cfg, classes) -> None:
    """--dry-run: one line per step (name, parents, base Task, queue), then its Overrides."""
    for step in plan(cfg, classes):
        parents = ", ".join(step["parents"]) or "-"
        print(f"{step['name']:18} after {parents:58} base={step['base_task_name']:14} "
              f"queue={step['execution_queue']}")
        print(f"{'':18}    {step['parameter_override']}")


def main():
    args = parse_args()

    # 1. the pipeline YAML, with the command-line flags applied
    cfg = load_pipeline_config(args)
    chosen_classes = args.classes.split(",") if args.classes else None

    # 2. optional: does production look like the training data? (local, before anything is created)
    if args.prod_dir:
        check_production_locally(args)

    # 3. print, or create and start
    if args.dry_run:
        print_plan(cfg, chosen_classes)
        return
    require_param(cfg, "data.clearml_dataset_id", "the id printed by python -m src.data.upload")
    pipe = build(cfg, chosen_classes)
    if args.local:
        pipe.start_locally(run_pipeline_steps_locally=args.steps_local)
    else:
        pipe.start(queue=cfg.controller_queue)


if __name__ == "__main__":
    main()
