"""After training: score every test-time augmentation x threshold on the sweep split, to pick a threshold per class.

Words used below:
  TTA        test-time augmentation: run the model on flipped / rotated copies, undo the flip on each output, average
  TTA set    which copies: none (1), flip (4), d4 (all 8 rotations and mirrors)
  threshold  the probability above which a pixel counts as the class (sweep.thresholds: 0.30, 0.35 ... 0.90)
The server runs no TTA, so the threshold it gets is the best one at TTA "none" (src/export_onnx.threshold_from_rows).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .module import confusion, iou_f1, precision_recall

TTA_SETS = {                                                    # (k rot90 steps, horizontal flip)
    "none": [(0, False)],
    "flip": [(0, False), (0, True), (2, True), (2, False)],     # id, h-flip, v-flip, h+v-flip
    "d4": [(k, f) for k in range(4) for f in (False, True)],    # the full dihedral group
}


def _fwd(x, k, f):
    """One TTA view: mirror (if f), then rotate k x 90 degrees."""
    return torch.rot90(x.flip(-1) if f else x, k, (-2, -1))


def _inv(x, k, f):
    """Undo _fwd on the model's output, so every view lines up with the original tile."""
    x = torch.rot90(x, -k, (-2, -1))
    return x.flip(-1) if f else x


@torch.no_grad()
def run_sweep(module, loader, cfg, device) -> tuple[pd.DataFrame, dict]:
    """One row per (tta, threshold): mean `iou`/`f1`/`precision`/`recall` over classes, plus the same per class
    (`iou_<class>` ...). best = the row with the best mean; best["class_thresholds"] = the best threshold per class
    at that tta."""
    s, names = cfg.sweep, module.names
    thresholds = torch.as_tensor(np.arange(s.thresholds.start, s.thresholds.stop + 1e-9, s.thresholds.step),
                                 dtype=torch.float32, device=device)
    module.to(device).eval()
    rows = []
    for tta in s.tta:
        counts = torch.zeros(len(thresholds), len(names), 3, device=device)       # (threshold, class, tp/fp/fn)
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            views = [_inv(module(_fwd(x, k, f)).sigmoid(), k, f) for k, f in TTA_SETS[tta]]
            probs = torch.stack(views).mean(0)                                    # the TTA average
            # every threshold at once: (T, 1, 1, 1, 1) against (1, B, C, H, W); sum over batch, H, W -> (T, C, 3)
            above = (probs[None] > thresholds.view(-1, 1, 1, 1, 1)).float()
            counts += confusion(above, y, (1, 3, 4))
        iou, f1 = iou_f1(counts)
        precision, recall = precision_recall(counts)
        scores = {"iou": iou, "f1": f1, "precision": precision, "recall": recall}                 # each (T, C)
        for t_index, threshold in enumerate(thresholds.tolist()):
            row = {"tta": tta, "threshold": round(threshold, 4),
                   **{metric: values[t_index].mean().item() for metric, values in scores.items()}}
            for c, name in enumerate(names):
                row |= {f"{metric}_{name}": values[t_index, c].item() for metric, values in scores.items()}
            rows.append(row)
    table = pd.DataFrame(rows)
    best = table.loc[table[s.metric].idxmax()].to_dict()
    at_best_tta = table[table.tta == best["tta"]]
    best["class_thresholds"] = {name: float(at_best_tta.loc[at_best_tta[f"{s.metric}_{name}"].idxmax(), "threshold"])
                                for name in names}
    return table, best


def report_sweep(reporter, table, best, metric):
    """Send the sweep to ClearML: the whole table, one IoU curve per TTA set (x = threshold x 100), the
    precision / recall trade-off at the best TTA, and the best values as single numbers."""
    reporter.table("sweep", "tta x threshold", table)
    for r in table.itertuples():
        reporter.scalar("sweep/iou", r.tta, r.iou, int(round(r.threshold * 100)))
    for r in table[table.tta == best["tta"]].itertuples():   # a higher threshold trades recall for precision
        x = int(round(r.threshold * 100))
        reporter.scalar(f"sweep/precision_recall ({best['tta']})", "precision", r.precision, x)
        reporter.scalar(f"sweep/precision_recall ({best['tta']})", "recall", r.recall, x)
    for m in ("iou", "f1", "precision", "recall"):            # at the best threshold (the one that maximises `metric`)
        reporter.single(f"sweep_best_{m}", best[m])
    reporter.single("sweep_best_threshold", best["threshold"])
    for name, threshold in best["class_thresholds"].items():
        reporter.single(f"sweep_best_threshold_{name}", threshold)
