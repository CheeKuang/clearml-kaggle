"""ClearML pipeline, ONE MODEL PER CLASS (production serves one model per class).

    domain_check ───┐   (train <-> production images)
    label_check ────┤   (train <-> val)
    leakage_check ──┼─> all gates ───┬─> train_<class> ─┐   (train/val scenes <-> the frozen test set)
    serve_gate_pre ─┘                │        ...       ├─> serve_gate_post
                                     └─> train_<class> ─┘
    pre: untrained models of the configured architectures; post: the real exported ONNX models, all together

  python -m src.orchestration.pipeline --dry-run          # print the steps and their overrides, touch nothing
  python -m src.orchestration.pipeline --local --queue kaggle --param data.clearml_dataset_id=<id> \
      --train-param train.epochs=2 --train-param train.batch_size=4
  python -m src.orchestration.pipeline --local --classes road,water ...   # some classes (the gates check only those)

PipelineController -> add_step (one per base Task) -> start. A step that exits non-zero (gates use 2) fails, and its
children are never created.
"""
from __future__ import annotations

import argparse

from omegaconf import OmegaConf


def overrides(*param_dicts) -> dict:
    """{"architecture": "unet"} -> {"Overrides/architecture": "unet"} (the section Task.connect(name="Overrides") made)."""
    return {f"Overrides/{k}": str(v).lower() if isinstance(v, bool) else str(v)
            for d in param_dicts for k, v in d.items() if v is not None}


def plan(c, classes: list[str] | None = None) -> list[dict]:
    """The pipeline as plain data: one dict of add_step() arguments per step, in dependency order."""
    names = classes or list(c.classes)
    if unknown := [n for n in names if n not in c.classes]:
        raise SystemExit(f"unknown classes {unknown}; pipeline.yaml has {list(c.classes)}")
    spec = ",".join(f"{n}={c.classes[n].architecture}:{c.classes[n].encoder}" for n in names)

    def step(name, kind, parents=(), extra=None):
        return {"name": name, "parents": list(parents), "base_task_project": c.project,
                "base_task_name": c.steps[kind].task, "execution_queue": c.steps[kind].queue,
                "parameter_override": overrides(c.params, extra or {})}

    GATES = ["domain_check", "label_check", "leakage_check", "serve_gate_pre"]
    trains = [step(f"train_{n}", "train", GATES,
                   {**c.train_params, "data": c.classes[n].get("data", n), "architecture": c.classes[n].architecture,
                    "encoder": c.classes[n].encoder, "loss": c.classes[n].get("loss")}) for n in names]
    return [step("domain_check", "domain_check", extra={"data": c.get("check_data", "loveda")}),
            step("label_check", "label_check", extra={"data": c.get("check_data", "loveda")}),
            step("leakage_check", "leakage_check", extra={**c.get("leakage_params", {}), "data": c.get("check_data", "loveda")}),
            step("serve_gate_pre", "serve_gate", extra={**c.serve_params, "serve.source": "random", "serve.spec": spec}),
            *trains,
            step("serve_gate_post", "serve_gate", [t["name"] for t in trains], {**c.serve_params, "serve.source": "tasks"})]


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
    from clearml import PipelineController

    pipe = PipelineController(name=c.name, project=c.project, version=c.version, add_pipeline_tags=True)
    for step in plan(c, classes):
        project, name = step.pop("base_task_project"), step.pop("base_task_name")   # add_step takes the id, not these
        pipe.add_step(**step, base_task_id=newest_base_task_id(project, name))
    return pipe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pipeline/pipeline.yaml")
    ap.add_argument("--dry-run", action="store_true", help="print the steps and exit (no ClearML calls)")
    ap.add_argument("--local", action="store_true", help="run the controller in this process")
    ap.add_argument("--steps-local", action="store_true", help="with --local: also run the steps in this process")
    ap.add_argument("--queue", help="send every step to this queue instead of the ones in the config")
    ap.add_argument("--classes", help="comma separated subset of the classes in the config")
    ap.add_argument("--prod-dir", help="folder of production images: before anything is created, check on THIS machine how different they "
                                       "look from the training data (src/gates/production_shift.py). Nothing is uploaded")
    ap.add_argument("--prod-root", default="data/oem_416", help="the prepared training data on this machine, used for that check")
    ap.add_argument("--prod-max-shift", type=float, default=0.5, help="a production score above this is flagged (and stops the launch with --prod-stop)")
    ap.add_argument("--prod-stop", action="store_true", help="exit with code 2 instead of launching when the production score is above --prod-max-shift")
    for flag, where in (("param", "every step"), ("train-param", "the train steps"), ("serve-param", "the serve gates"),
                        ("leakage-param", "the leakage gate")):
        ap.add_argument(f"--{flag}", action="append", default=[], metavar="KEY=VALUE", help=f"override on {where}")
    a = ap.parse_args()

    cfg = OmegaConf.load(a.config)
    if a.queue:
        for step in cfg.steps.values():
            step.queue = a.queue
    for key, given in (("params", a.param), ("train_params", a.train_param), ("serve_params", a.serve_param),
                       ("leakage_params", a.leakage_param)):
        cfg[key] = OmegaConf.merge(cfg[key], dict(kv.split("=", 1) for kv in given))
    chosen = a.classes.split(",") if a.classes else None

    if a.prod_dir:                                  # a local check of the controller's own machine: production images never leave it
        from ..gates.production_shift import run_check

        shift = run_check(a.prod_dir, root=a.prod_root, warn_above=a.prod_max_shift)["max_production_shift"]
        if a.prod_stop and shift > a.prod_max_shift:
            print(f"PRODUCTION SHIFT {shift:.2f} > {a.prod_max_shift}: not launching (leave out --prod-stop to launch anyway)")
            raise SystemExit(2)                     # exit code 2 = a gate was violated, as in src/common/clearml_utils.fail_gate

    if "Overrides/data.clearml_test_dataset_id" not in overrides(cfg.params):      # checked even for --dry-run
        raise SystemExit("data.clearml_test_dataset_id is not set: pass --param data.clearml_test_dataset_id=<id> "
                         "(the frozen test set made by python -m src.data.make_test_set --upload)")
    if a.dry_run:
        for s in plan(cfg, chosen):
            print(f"{s['name']:18} after {', '.join(s['parents']) or '-':58} base={s['base_task_name']:14} queue={s['execution_queue']}")
            print(f"{'':18}    {s['parameter_override']}")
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
