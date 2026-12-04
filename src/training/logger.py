"""A Lightning Logger that sends every metric to ClearML.

Lightning calls log_metrics() with keys like "val/iou"; this turns the key into a ClearML chart and line:
    "val/iou"  -> title "val",     series "iou"     (one chart "val", one line "iou" on it)
    "lr"       -> title "metrics", series "lr"      (a key without "/")
The x axis is the epoch, so every curve (and val/iou, the HPO objective) shares it.

The same numbers are also drawn as two summary charts:
    "loss"  with the lines train, val
    "IoU"   with one line per class (val/iou_<class>) and the line mean (val/iou)
A model with one class has no val/iou_<class> key, so its IoU line is named after the class.
"""
from __future__ import annotations

from lightning.pytorch.loggers import Logger
from lightning.pytorch.utilities import rank_zero_only

UNGROUPED_TITLE = "metrics"                  # the chart for keys without a "/"


class ClearMLLogger(Logger):
    def __init__(self, task, class_names=()):
        super().__init__()
        self._task, self._log = task, task.get_logger()
        self._class_names = list(class_names)

    @property
    def name(self) -> str:
        return self._task.name

    @property
    def version(self) -> str:
        return self._task.id

    @property
    def experiment(self):
        return self._log

    @rank_zero_only
    def log_hyperparams(self, params, *args, **kwargs):
        pass                                    # owned by Task.connect / connect_configuration (Hydra is the authority)

    @rank_zero_only
    def log_metrics(self, metrics, step=None):
        epoch = int(metrics.get("epoch", step or 0))        # the x axis; Lightning puts the epoch in the dict
        for key, value in metrics.items():
            if key == "epoch":
                continue
            title, _, series = key.partition("/")
            if series:
                self._log.report_scalar(title, series, float(value), epoch)
            else:
                self._log.report_scalar(UNGROUPED_TITLE, key, float(value), epoch)
            self._report_summary_charts(key, float(value), epoch)

    def _report_summary_charts(self, key: str, value: float, epoch: int):
        """Draw the keys that belong on the "loss" and "IoU" charts a second time, on those charts."""
        if key in ("train/loss", "val/loss"):
            self._log.report_scalar("loss", key.split("/")[0], value, epoch)           # lines: train, val
        elif key == "val/iou":
            self._log.report_scalar("IoU", "mean", value, epoch)
            if len(self._class_names) == 1:                                            # one class: mean IS that class
                self._log.report_scalar("IoU", self._class_names[0], value, epoch)
        elif key.startswith("val/iou_"):
            self._log.report_scalar("IoU", key[len("val/iou_"):], value, epoch)        # one line per class

    @rank_zero_only
    def report_image(self, title, series, image, iteration):
        self._log.report_image(title, series, iteration=iteration, image=image)

    @rank_zero_only
    def finalize(self, status: str) -> None:
        self._task.flush(wait_for_uploads=True)    # wait until every number and picture is on the server
