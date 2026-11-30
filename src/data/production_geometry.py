"""Geometric training augmentation that imitates what the Chisel server feeds the model: black edges, and other scales.

Production crops are circles (alpha 0 outside) and the server pads the edge slices of every image with black (0), so a model
sees tiles with black corners and bands. The training crops are full squares of 0.6 m per pixel, so without this the model
never sees a black area, and Google's imagery varies a little around 0.6 m. Two effects, each with its own probability:

  blank_edges   black out a band along one side, or everything outside a circle; the label there becomes "not the class"
  rescale       zoom the tile by a factor (above 1 = zoom in and crop, below 1 = zoom out and pad with black); the image is
                resized bilinear, the label nearest-neighbour, so the label stays 0 / 1

Both take and return an (image (bands, H, W) float, mask (classes, H, W) float) pair of the same size. Enable them with
`augment.edges.enabled` and `augment.scale.enabled`; they run last, after the flips and the production-look effects
(the server pads AFTER the image exists, so the black is never hazed or blurred).
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F


def _u(lo: float, hi: float) -> float:
    return lo + (hi - lo) * float(torch.rand(1))


def _keep_band(h: int, w: int, max_frac: float) -> torch.Tensor:
    """(h, w) bool, False in a band of up to max_frac of the tile along one random side."""
    keep = torch.ones(h, w, dtype=torch.bool)
    side = int(torch.randint(0, 4, (1,)))
    n = int(_u(0.05, max(0.05, max_frac)) * (h if side < 2 else w))
    if side == 0:
        keep[:n] = False
    elif side == 1:
        keep[h - n:] = False
    elif side == 2:
        keep[:, :n] = False
    else:
        keep[:, w - n:] = False
    return keep


def _keep_circle(h: int, w: int, max_frac: float) -> torch.Tensor:
    """(h, w) bool, True inside a circle: its radius is between (1 - max_frac) and 1 of half the tile, its centre a little off."""
    radius = min(h, w) / 2 * (1 - _u(0, max_frac))
    cy, cx = h / 2 + _u(-1, 1) * max_frac * h / 4, w / 2 + _u(-1, 1) * max_frac * w / 4
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    return (yy + 0.5 - cy) ** 2 + (xx + 0.5 - cx) ** 2 <= radius ** 2


def blank_edges(a) -> Callable:
    """The augmentation of conf `augment.edges` (p, max_frac): returns a function (image, mask) -> (image, mask)."""
    def apply(image, mask):
        if not torch.rand(1) < a.p:
            return image, mask
        h, w = image.shape[-2:]
        keep = _keep_band(h, w, a.max_frac) if torch.rand(1) < 0.5 else _keep_circle(h, w, a.max_frac)
        return image * keep, mask * keep
    return apply


def rescale(a) -> Callable:
    """The augmentation of conf `augment.scale` (p, range): returns a function (image, mask) -> (image, mask)."""
    low, high = a.range

    def apply(image, mask):
        if not torch.rand(1) < a.p:
            return image, mask
        h, w = image.shape[-2:]
        zoom = _u(low, high)
        size = (max(1, round(h * zoom)), max(1, round(w * zoom)))
        big_image = F.interpolate(image[None], size=size, mode="bilinear", align_corners=False)[0]
        big_mask = F.interpolate(mask[None], size=size, mode="nearest")[0]
        if size[0] >= h and size[1] >= w:                       # zoomed in: a random h x w window of the larger tile
            top, left = int(torch.randint(0, size[0] - h + 1, (1,))), int(torch.randint(0, size[1] - w + 1, (1,)))
            return big_image[:, top:top + h, left:left + w], big_mask[:, top:top + h, left:left + w]
        out_image, out_mask = torch.zeros_like(image), torch.zeros_like(mask)     # zoomed out: black around, label 0
        top, left = int(torch.randint(0, h - size[0] + 1, (1,))), int(torch.randint(0, w - size[1] + 1, (1,)))
        out_image[:, top:top + size[0], left:left + size[1]] = big_image
        out_mask[:, top:top + size[0], left:left + size[1]] = big_mask
        return out_image, out_mask
    return apply
