"""The glue between Hydra (our settings) and ClearML (the record of every run).

Every entry point (train.py and the gates) calls init_clearml(cfg) first. It does, in order:
  1. Warn about files git does not know: an agent that runs this task later will not have them.
  2. Tell ClearML the packages it cannot find by reading the imports (it copies this list to the agent).
  3. Create the Task on the ClearML server (Task.init).
  4. Connect the editable settings as the "Overrides" section; on an agent, rebuild the config from what a
     clone changed.
  5. Record the final config (Configuration -> resolved_config, and Hyperparameters -> Resolved), labels and tags.
  6. If clearml.execute_remotely is true: stop here and send this run to a queue instead.

Words used below:
  tunable keys   the settings a ClearML clone may change: the list clearml.tunable in conf/config.yaml
  Overrides      the Hyperparameters section that holds those keys, one field each ("Overrides/train.epochs")
  recompose      build the Hydra config again, with the changed keys as command-line overrides
  gate           a check that stops a pipeline: fail_gate() marks the Task failed and exits with code 2

How remote runs get their settings:
  * Hydra is the only config authority; ClearML never edits the YAML files.
  * Only keys in clearml.tunable can be changed remotely. When an agent runs a clone whose Overrides were edited
    (UI, HPO, pipeline), the new values come back from task.connect() and the config is recomposed.
Traps handled here (do not undo):
  * connect() updates the dict you pass IN PLACE on remote runs -> compare against a copy.
  * connect() casts remote values to the local default's type (0.3 over an int 8 is dropped) -> connect text.
  * ClearML stores None as "None" or "" -> _fmt() maps both to Hydra's `null`.
  * A clone carries the base task's value of EVERY tunable key -> only keys whose value differs from the base are
    applied, so a group switch (loss=road) keeps the group's own values. Hyperparameters -> Resolved shows what ran.
"""
from __future__ import annotations

import re
import sys
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from ..data.tiles import class_names
from . import offline
from .envinfo import git_state

try:
    from clearml import Task
except ImportError:  # runs without clearml installed
    Task = None

# Imported lazily (Hydra _target_ strings, inside functions), so ClearML's static analysis misses them.
FORCED_REQUIREMENTS = ["lightning", "pandas", "segmentation_models_pytorch", "torchgeo", "hydra-core", "omegaconf",
                       "rasterio", "scikit-learn", "scipy", "onnxruntime", "opencv-python-headless",
                       "onnx-graphsurgeon"]
# torch.onnx.export imports onnx; onnx >= 1.19 needs protobuf 6 and will not load next to Kaggle's system
# protobuf 5 (its `google.*` namespace wins over a venv copy). onnx < 1.19 has no such check.
PINNED_REQUIREMENTS = [("onnx", "<1.19"), ("protobuf", "<6")]

GATE_FAILED_EXIT_CODE = 2                     # pipelines read a non-zero exit as "step failed"; 2 = "a gate said no"
STATUS_MESSAGE_LIMIT = 500                    # characters of the reason shown on a failed Task
NEEDS_QUOTES = re.compile(r"[=,:\[\]{}()\s'\"\\]")   # characters a Hydra override value cannot hold unquoted


# ---------------------------------------------------------------------------------------------------------------------
# Sending numbers and settings to ClearML
# ---------------------------------------------------------------------------------------------------------------------

class Reporter:
    """A thin wrapper around task.get_logger(). Every call does nothing when ClearML is off (task is None),
    so the rest of the code never has to check."""

    def __init__(self, task: Any | None):
        self.task = task
        self.logger = task.get_logger() if task is not None else None

    def scalar(self, title: str, series: str, value: float, iteration: int = 0):
        """One point of a curve (title = the chart, series = the line on it). Also printed to the console."""
        if self.logger:
            self.logger.report_scalar(title, series, float(value), iteration)
        print(f"[{title}/{series}] it={iteration} {float(value):.5f}")

    def single(self, name: str, value: float):
        """One number with no curve (a column in the experiments table), e.g. best_val_iou."""
        if self.logger:
            self.logger.report_single_value(name, float(value))

    def histogram(self, title: str, series: str, values, iteration: int = 0, xlabels=None):
        if self.logger:
            self.logger.report_histogram(title, series, values=values, iteration=iteration, xlabels=xlabels)

    def table(self, title: str, series: str, df, iteration: int = 0):
        if self.logger:
            self.logger.report_table(title, series, iteration=iteration, table_plot=df)

    def params(self, section: str, values: dict):
        """Write `values` as their own section of the Hyperparameters tab. Display only: nothing reads them back
        (edit "Overrides" to change a run)."""
        if self.task:
            self.task.update_parameters({f"{section}/{key}": _fmt(value) for key, value in values.items()})


def flatten(nested: dict, prefix: str = "") -> dict:
    """{"a": {"b": 1}} -> {"a.b": 1}: one dotted key per value, as the Hyperparameters tab shows them."""
    flat = {}
    for key, value in nested.items():
        if isinstance(value, dict) and value:
            flat.update(flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def fail_gate(task, reason: str, message: str):
    """A gate was violated: mark the Task failed (so a pipeline stops) and exit with code 2."""
    if task:
        task.mark_failed(status_reason=reason, status_message=message[:STATUS_MESSAGE_LIMIT])
    print(f"{reason.upper().replace('_', ' ')} FAILED: {message}")
    sys.exit(GATE_FAILED_EXIT_CODE)


# ---------------------------------------------------------------------------------------------------------------------
# Turning ClearML values back into Hydra overrides
# ---------------------------------------------------------------------------------------------------------------------

def _fmt(value: Any) -> str:
    """A value as the text of a Hydra override (`key=<this>`); also the one form used to compare values.
    True -> "true", None / "None" / "" -> "null" (ClearML stores None both ways), anything else -> str()."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None or value in ("None", ""):
        return "null"
    return str(value)


def _quote(text: str) -> str:
    """Quote an override value when Hydra needs it: values with = , : [ ] { } ( ) quotes or spaces."""
    if not NEEDS_QUOTES.search(text):
        return text
    return "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"


def recompose(hc: HydraConfig, tunables: dict[str, Any]) -> DictConfig:
    """Build the config again: the run's original command line, minus the tunable keys, plus `key=value` for each
    tunable key. The edited values come last, so they win."""
    original_overrides = [o for o in hc.overrides.task if o.lstrip("+~").split("=")[0] not in tunables]
    edited_overrides = [f"{key}={_quote(_fmt(value))}" for key, value in tunables.items()]
    return hydra.compose(config_name=hc.job.config_name, overrides=original_overrides + edited_overrides)


# ---------------------------------------------------------------------------------------------------------------------
# init_clearml and its steps
# ---------------------------------------------------------------------------------------------------------------------

def _warn_about_untracked_files() -> None:
    """Step 1. An agent clones the commit and applies the diff of TRACKED files; new files are in neither."""
    if untracked := git_state()["untracked"]:
        print(f"[clearml] WARNING: {len(untracked)} file(s) under src/ or conf/ are not in git, "
              f"so a remote run of this Task will not have them (commit and push first): {untracked[:10]}",
              flush=True)


def _declare_packages() -> None:
    """Step 2, before Task.init. The agent installs exactly the versions recorded here, so an offline image must
    match them."""
    for package in FORCED_REQUIREMENTS:
        Task.add_requirements(package)
    for package, version in PINNED_REQUIREMENTS:
        Task.add_requirements(package, version)


def _start_task(c: DictConfig):
    """Step 3. Create the Task (in a local zip instead, when CHISEL_OFFLINE=record: tools/import_offline.py)."""
    if offline.mode() == "record":
        Task.set_offline(offline_mode=True)
    return Task.init(project_name=c.project, task_name=c.task_name, task_type=Task.TaskTypes.training,
                     tags=list(c.tags), reuse_last_task_id=False, output_uri=c.output_uri,
                     auto_connect_frameworks={"hydra": False})            # Hydra is handled here (one authority)


def _tunable_values(cfg: DictConfig, hc: HydraConfig) -> dict[str, str]:
    """The current value of every tunable key, as override text. A config group (data, loss, ...) is given by the
    option NAME Hydra chose ("oem_road"), not by its whole block of keys.
    A group key with no choice (the run started from a composed file, run_config/config.yaml) holds a whole block,
    which is not an override, so it is left out."""
    choices = hc.runtime.choices
    values = {}
    for key in cfg.clearml.tunable:
        if key in choices:
            values[key] = _fmt(choices[key])
        elif not OmegaConf.is_config(OmegaConf.select(cfg, key)):
            values[key] = _fmt(OmegaConf.select(cfg, key))
    return values


def _apply_remote_overrides(task, cfg: DictConfig, hc: HydraConfig) -> DictConfig:
    """Step 4. Connect the tunable keys as "Overrides". Run by you, this only records them. Run by an agent, the
    clone's values come back, and the config is rebuilt with the ones that CHANGED (see "Traps" at the top)."""
    current = _tunable_values(cfg, hc)
    before = dict(current)                             # a copy: connect() may change `current` in place
    returned = {key: _fmt(value) for key, value in task.connect(current, name="Overrides").items()}
    # Only the values the clone CHANGED: a clone inherits the base task's value of every key, so re-applying an
    # unchanged loss.bce_weight=0.5 after loss=road would override road.yaml's own weight.
    if changed := {key: value for key, value in returned.items() if value != before.get(key)}:
        cfg = recompose(hc, changed)
        print(f"[clearml] config recomposed with remote overrides: {changed}")
    return cfg


def _record_final_config(task, cfg: DictConfig) -> None:
    """Step 5. What really ran: the whole config as one block, the same one value per field (columns in the
    experiments table, side by side in Compare), the class labels and searchable tags."""
    final = OmegaConf.to_container(cfg, resolve=True)
    task.connect_configuration(final, name="resolved_config",
                               description="Final Hydra config after overrides", ignore_remote_overrides=True)
    Reporter(task).params("Resolved", {key: value for key, value in flatten(final).items()
                                       if not key.startswith("clearml.")})
    task.connect_label_enumeration({"background": 0, **{name: i + 1 for i, name in enumerate(class_names(cfg.data))}})
    task.add_tags([str(cfg.model.arch), str(cfg.model.encoder_name), str(cfg.pretrain.source)])


def init_clearml(cfg: DictConfig) -> tuple[Any | None, DictConfig]:
    """Create the ClearML Task and return (task, final config). Returns (None, cfg) when ClearML is off
    (clearml.enabled=false, or clearml not installed). The six steps are described at the top of this file."""
    if not cfg.clearml.enabled or Task is None:
        return None, cfg
    c, hc = cfg.clearml, HydraConfig.get()

    _warn_about_untracked_files()
    _declare_packages()
    task = _start_task(c)
    cfg = _apply_remote_overrides(task, cfg, hc)
    # the recompose above builds a fresh config from the YAML (e.g. a pipeline step's encoder=mit_b0_imagenet is back
    # to pretrain.source=smp = a download), so CHISEL_OFFLINE is applied again; a second apply changes nothing else
    cfg = offline.apply(cfg)
    _record_final_config(task, cfg)

    # Step 6: send this run to an agent queue instead of running it here (an agent runs an existing clone)
    if c.execute_remotely:
        task.execute_remotely(queue_name=c.queue, clone=c.clone_on_remote, exit_process=True)
    return task, cfg
