"""The LightningModule: the network, its loss, and the scores logged after every epoch.

Lightning calls the methods below; you never call them yourself:
  training_step         one batch: forward, loss, log train/loss and the learning rates
  on_train_epoch_start  freeze / unfreeze the encoder (train.freeze_encoder, train.unfreeze_at_epoch)
  validation_step       one val batch: count tp / fp / fn at threshold 0.5, log val/loss
  on_validation_epoch_end   IoU, F1, precision, recall from the counts; keep the best; send a sample picture
  configure_optimizers  AdamW (or optimizer.name) with two learning rates, and a cosine schedule

Words used below:
  logits     the raw network output, any real number per pixel; sigmoid(logits) is the probability 0..1
  tp/fp/fn   true positive (marked and right), false positive (marked, wrong), false negative (missed)
  IoU        tp / (tp + fp + fn) over ALL pixels of the val split (counts summed first, never a mean of tiles)
  multi-label  every class is its own binary mask, so a pixel may be in several classes
"""
from __future__ import annotations

import lightning as L
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

from ..data.tiles import class_names
from ..model_factory import build_model
from .logger import ClearMLLogger

# probability above which a pixel counts as the class during training (the sweep picks the real one afterwards)
VAL_THRESHOLD = 0.5
EPS = 1e-8               # keeps 0 / 0 at 0 when a class is absent


# ---------------------------------------------------------------------------------------------------------------------
# Scores from counts (also used by src/training/sweep.py)
# ---------------------------------------------------------------------------------------------------------------------

def confusion(pred, y, dims) -> torch.Tensor:
    """tp, fp, fn summed over `dims`, stacked on a new last axis. `pred` and `y` are 0/1 tensors."""
    tp, fp, fn = pred * y, pred * (1 - y), (1 - pred) * y
    return torch.stack([tp.sum(dims), fp.sum(dims), fn.sum(dims)], -1)


def iou_f1(counts):
    """IoU = tp / (tp + fp + fn) and F1 = 2 tp / (2 tp + fp + fn), from the counts of confusion()."""
    tp, fp, fn = counts.unbind(-1)
    return tp / (tp + fp + fn + EPS), 2 * tp / (2 * tp + fp + fn + EPS)


def precision_recall(counts):
    """precision = tp / (tp + fp): of what the model marked, how much was right. recall = tp / (tp + fn): of what was
    there, how much the model found. (F1 is their harmonic mean.)"""
    tp, fp, fn = counts.unbind(-1)
    return tp / (tp + fp + EPS), tp / (tp + fn + EPS)


def overlay(x, y, p) -> np.ndarray:
    """The picture sent to ClearML: the image, with the prediction in red and the ground truth in green."""
    rgb = x[:3].clone() if x.shape[0] >= 3 else x[:1].repeat(3, 1, 1)
    picture = (rgb - rgb.min()) / (rgb.max() - rgb.min() + EPS)               # stretch to 0..1 for display
    picture[0] = torch.where(p[0] > VAL_THRESHOLD, 1.0, picture[0])           # red channel: predicted
    picture[1] = torch.where(y[0] > VAL_THRESHOLD, 1.0, picture[1])           # green channel: true
    return (picture.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------------------------
# The module
# ---------------------------------------------------------------------------------------------------------------------

class SegModule(L.LightningModule):
    """Single device (metrics are not synced across ranks). `val/iou`, `val/f1`, `val/precision` and `val/recall`
    are the MEAN over classes (`val/iou` is the checkpoint and HPO objective); `val/<metric>_<class>` is logged when
    there are several classes."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg                          # the Hydra config stays the source of truth (no save_hyperparameters)
        self.model = build_model(cfg)
        self.names = class_names(cfg.data)
        dice_mode = "binary" if len(self.names) == 1 else "multilabel"
        self.dice = smp.losses.DiceLoss(dice_mode, from_logits=True)
        self.best_iou, self.best_epoch = -1.0, -1

    def forward(self, x):
        return self.model(x)

    # --- loss ----------------------------------------------------------------------------------------------------

    def loss(self, logits, y):
        """loss.bce_weight x BCE + loss.dice_weight x Dice. BCE judges every pixel; Dice judges the overlap of the whole
        shape, so a rare class still counts. loss.pos_weight makes a missed positive pixel cost more in BCE."""
        c = self.cfg.loss
        pos_weight = None
        if c.pos_weight is not None:            # one number, or one per class (broadcast over H, W)
            pos_weight = torch.as_tensor(c.pos_weight, dtype=torch.float32, device=logits.device)
            if pos_weight.ndim == 1:
                pos_weight = pos_weight.view(-1, 1, 1)
        bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        return c.bce_weight * bce + c.dice_weight * self.dice(logits, y)

    # --- training --------------------------------------------------------------------------------------------------

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = self.loss(self(x), y)
        lr_decoder = self.optimizers().param_groups[0]["lr"]                  # follows the cosine schedule
        lr_encoder = self.optimizers().param_groups[1]["lr"]                  # lr x optimizer.encoder_lr_mult
        self.log("train/loss", loss, on_step=False, on_epoch=True)
        self.log("train/lr", lr_decoder, on_step=False, on_epoch=True)
        self.log("train/lr_encoder", lr_encoder, on_step=False, on_epoch=True)
        return loss

    def set_encoder_frozen(self, epoch: int) -> bool:
        """train.freeze_encoder: the encoder does not train. With train.unfreeze_at_epoch = N it is frozen for epochs
        0..N-1 and trains from epoch N on (stage 1: the new decoder learns on the pretrained features; stage 2:
        everything is fine-tuned). A frozen encoder is also kept in eval mode so its BatchNorm statistics do not move.
        Returns True when the encoder is frozen in this epoch."""
        c = self.cfg.train
        if not c.get("freeze_encoder"):
            return False
        until = c.get("unfreeze_at_epoch")
        frozen = until is None or epoch < int(until)
        for p in self.model.encoder.parameters():
            p.requires_grad = not frozen
        self.model.encoder.train(not frozen)
        if until is not None and epoch == int(until):
            lr_mult = float(self.cfg.optimizer.get("encoder_lr_mult", 1.0))
            print(f"[unfreeze] epoch {epoch}: the encoder trains from here (learning rate x {lr_mult})", flush=True)
        return frozen

    def on_train_epoch_start(self):
        self.set_encoder_frozen(self.current_epoch)

    # --- validation ------------------------------------------------------------------------------------------------

    def on_validation_epoch_start(self):
        self._counts = torch.zeros(len(self.names), 3, device=self.device)     # per class: tp, fp, fn

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        probs = logits.sigmoid()
        self._counts += confusion((probs > VAL_THRESHOLD).float(), y, (0, 2, 3))   # summed over batch, H, W
        self.log("val/loss", self.loss(logits, y), on_step=False, on_epoch=True)
        if batch_idx == 0:                      # the picture sent to ClearML at the end of the epoch
            self._sample = (x[0].float().cpu(), y[0].cpu(), probs[0].float().cpu())

    def on_validation_epoch_end(self):
        iou, f1 = iou_f1(self._counts)          # one value per class
        precision, recall = precision_recall(self._counts)
        metrics = {"val/iou": iou.mean(), "val/f1": f1.mean(), "val/precision": precision.mean(),
                   "val/recall": recall.mean()}
        if len(self.names) > 1:
            for key, per_class in (("iou", iou), ("f1", f1), ("precision", precision), ("recall", recall)):
                metrics |= {f"val/{key}_{name}": value for name, value in zip(self.names, per_class)}
        self.log_dict(metrics)
        if self.trainer.sanity_checking:
            return
        if metrics["val/iou"].item() > self.best_iou:
            self.best_iou, self.best_epoch = metrics["val/iou"].item(), self.current_epoch
        if isinstance(self.logger, ClearMLLogger):
            x, y, p = self._sample
            for c, name in enumerate(self.names):
                self.logger.report_image(f"val/samples_{name}", "pred(red) vs gt(green)",
                                         overlay(x, y[c:c + 1], p[c:c + 1]), self.current_epoch)

    # --- optimizer -------------------------------------------------------------------------------------------------

    def configure_optimizers(self):
        """Two parameter groups: the decoder / head at optimizer.lr, the encoder at lr x optimizer.encoder_lr_mult
        (a gentler rate for the pretrained part). A frozen encoder keeps its place in the optimizer: parameters without
        a gradient are skipped, and they join in when unfrozen. The learning rate follows a cosine curve over
        train.epochs."""
        o = self.cfg.optimizer
        encoder_params = list(self.model.encoder.parameters())
        other_params = [p for p in self.parameters() if all(p is not q for q in encoder_params)]
        lr_mult = float(o.get("encoder_lr_mult", 1.0))
        groups = [{"params": other_params, "lr": o.lr}, {"params": encoder_params, "lr": o.lr * lr_mult}]
        optimizer = getattr(torch.optim, o.name)(groups, lr=o.lr, weight_decay=o.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.cfg.train.epochs)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
