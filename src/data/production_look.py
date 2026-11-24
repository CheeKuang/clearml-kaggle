"""Photometric training augmentation that imitates what Google imagery looks like in the Chisel app (Singapore, 0.6 m):
haze, mosaic patches (squares stitched from other dates: own brightness / colour / haze, straight edges), building shadows,
plus general colour jitter, light blur and sensor noise. Image only: the mask is NOT changed (nothing moves).

Input: a (3, H, W) float tensor in 0..1 (plain RGB / 255, as conf/data/_oem_base.yaml and the server use). Output: same, clamped.
Enable with `augment.photometric.enabled=true`; every effect has its own probability in conf `augment.photometric`."""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F


def _u(lo: float, hi: float) -> float:
    return lo + (hi - lo) * float(torch.rand(1))


def _jitter(x: torch.Tensor, a) -> torch.Tensor:
    """Brightness, contrast, saturation, gamma: the whole tile or one patch."""
    x = x * _u(1 - a.brightness, 1 + a.brightness)
    m = x.mean()
    x = (x - m) * _u(1 - a.contrast, 1 + a.contrast) + m
    g = x.mean(0, keepdim=True)
    x = (x - g) * _u(1 - a.saturation, 1 + a.saturation) + g
    return x.clamp(0, 1) ** _u(1 / (1 + a.gamma), 1 + a.gamma)


def _haze(x: torch.Tensor, strength: float, gradient: bool) -> torch.Tensor:
    """Blend toward a light, slightly blue-grey "air" colour; with `gradient`, stronger toward one side of the tile."""
    # blue-grey, as in the Singapore tiles
    air = torch.tensor([_u(0.60, 0.76), _u(0.66, 0.80), _u(0.76, 0.92)], dtype=x.dtype).view(3, 1, 1)
    t = torch.full_like(x[:1], strength)
    if gradient:
        h, w = x.shape[-2:]
        ang = _u(0, 2 * math.pi)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
        ramp = (math.cos(ang) * xx + math.sin(ang) * yy + 1.4) / 2.8           # 0..1 across the tile
        t = t * (0.25 + 0.75 * ramp)[None].to(x.dtype)
    return x * (1 - t) + air * t


def _patches(x: torch.Tensor, a) -> torch.Tensor:
    """1..max_patches axis-aligned rectangles on a 32 px grid that look like imagery from another date."""
    h, w = x.shape[-2:]
    out = x.clone()
    for _ in range(int(torch.randint(1, a.max_patches + 1, (1,)))):
        ph = int(torch.randint(4, max(5, h // 32 + 1), (1,))) * 32
        pw = int(torch.randint(4, max(5, w // 32 + 1), (1,))) * 32
        y0 = int(torch.randint(0, max(1, (h - ph) // 32 + 1), (1,))) * 32
        x0 = int(torch.randint(0, max(1, (w - pw) // 32 + 1), (1,))) * 32
        p = _jitter(out[:, y0:y0 + ph, x0:x0 + pw], a.jitter)
        if torch.rand(1) < 0.5:
            p = _haze(p, _u(0.1, a.haze_max), gradient=False)
        out[:, y0:y0 + ph, x0:x0 + pw] = p
    return out


def _soft(m: torch.Tensor, sigma: float) -> torch.Tensor:
    k = int(2 * math.ceil(2 * sigma) + 1)
    g = torch.exp(-((torch.arange(k) - k // 2) ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).to(m.dtype)
    c = m.shape[0]                                                  # each channel on its own (groups=c)
    # a separable Gaussian: blur along the rows, then along the columns (edges repeated, not zero-padded)
    m = F.conv2d(F.pad(m[None], (k // 2, k // 2, 0, 0), mode="replicate"),
                 g.view(1, 1, 1, k).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(m, (0, 0, k // 2, k // 2), mode="replicate"),
                    g.view(1, 1, k, 1).repeat(c, 1, 1, 1), groups=c)[0]


def _shadows(x: torch.Tensor, a) -> torch.Tensor:
    """Soft-edged dark areas (rotated rectangles, like building shadows on the ground), multiplied in."""
    h, w = x.shape[-2:]
    yy, xx = torch.meshgrid(torch.arange(h, dtype=x.dtype), torch.arange(w, dtype=x.dtype), indexing="ij")
    m = torch.zeros(1, h, w, dtype=x.dtype)
    for _ in range(int(torch.randint(1, a.max_shadows + 1, (1,)))):
        cy, cx, ang = _u(0, h), _u(0, w), _u(0, math.pi)
        lh, lw = _u(15, h / 6), _u(8, w / 12)            # half-lengths: shadows next to buildings, not big boxes
        u = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang)
        v = -(xx - cx) * math.sin(ang) + (yy - cy) * math.cos(ang)
        m = torch.maximum(m, ((u.abs() < lh) & (v.abs() < lw)).to(x.dtype)[None])
    m = _soft(m, sigma=_u(2, 6))
    return x * (1 - m * (1 - _u(*a.shadow_factor)))


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    return _soft(x, sigma)


def production_look(a) -> Callable:
    """The augmentation of conf `augment.photometric`: returns a function (x, y) -> (x, y) that changes the image only."""
    def apply(x, y):
        if torch.rand(1) < a.p_jitter:
            x = _jitter(x, a.jitter)
        if torch.rand(1) < a.p_haze:
            x = _haze(x, _u(0.05, a.haze_max), gradient=bool(torch.rand(1) < 0.5))
        if torch.rand(1) < a.p_patches:
            x = _patches(x, a)
        if torch.rand(1) < a.p_shadows:
            x = _shadows(x, a)
        if torch.rand(1) < a.p_blur:
            x = _blur(x, _u(0.5, 1.2))
        if torch.rand(1) < a.p_noise:
            x = x + torch.randn_like(x) * _u(0.005, 0.02)
        return x.clamp(0, 1), y
    return apply
