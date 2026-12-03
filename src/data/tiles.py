"""The training data as PyTorch sees it: one (image, mask) pair per tile.

Folder layout (any format rasterio reads, PNG in this project):
    <root>/<split>/images/<name>      the RGB tile
    <root>/<split>/masks/<name>       the labels, same file name

Two mask conventions, chosen by the data config:
  * `data.classes` set (conf/data/oem_road.yaml, loveda.yaml, ...): masks hold class IDS (OEM: 4 = road). Each entry
    of `classes` becomes one binary channel: 1 where the pixel's id is in that entry's list. Several entries =
    several independent channels (multi-label: a pixel may be in more than one).
  * `data.classes` null (conf/data/buildings.yaml): masks MUST already be binary; a pixel counts where mask > 0.
An item is (image, mask) as float tensors, image (bands, H, W) and mask (classes, H, W).

Words used below:
  split        train or val (the folder name comes from data.splits)
  augment      random flips / rotations (and optionally the production-look effects) applied to training tiles only
  class ratio  the share of a tile's pixels that belong to a class (0.032 = 3.2 % road)
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import Dataset

CLASS_ID_SAMPLE_MASKS = 8                    # masks read by check_class_ids to catch a wrong class list early
SINGLE_BINARY_CLASS_NAME = "building"        # the channel name when data.classes is null (binary masks)


# ---------------------------------------------------------------------------------------------------------------------
# Where the data is, and what the channels are called
# ---------------------------------------------------------------------------------------------------------------------

def resolve_root(cfg) -> Path:
    """The folder that holds <split>/images and <split>/masks.

    data.clearml_dataset_id set: a cached download of that ClearML Dataset (~2.25 GiB, ~20 s on Kaggle).
    With CHISEL_OFFLINE set: a local copy instead (src/common/offline.py: <CHISEL_DATA>/<id>/; with airgap only
    when it exists, else the internal server's Dataset). Otherwise: data.root as it is."""
    from ..common import offline

    if local := offline.dataset_folder(cfg.data.get("clearml_dataset_id"), cfg.data.get("root")):
        return local
    if dataset_id := cfg.data.get("clearml_dataset_id"):
        from clearml import Dataset as ClearMLDataset

        return Path(ClearMLDataset.get(dataset_id=dataset_id).get_local_copy())
    return Path(cfg.data.root)


def class_names(data_cfg) -> list[str]:
    """Names of the output channels: the keys of data.classes, or ["building"] for a single binary mask."""
    return list(data_cfg.classes) if data_cfg.get("classes") else [SINGLE_BINARY_CLASS_NAME]


def _read(path, bands=None) -> np.ndarray:
    """A raster as a (bands, H, W) array, optionally only its first `bands` bands."""
    import rasterio

    with rasterio.open(path) as src:
        array = src.read()
    return array[:bands] if bands else array


# ---------------------------------------------------------------------------------------------------------------------
# Augmentation (training split only)
# ---------------------------------------------------------------------------------------------------------------------

def flip_rotate(a) -> Callable:
    """The training augmentation of conf `augment`: a random horizontal flip, a random vertical flip and a random
    90-degree rotation, the SAME for the image and its mask (so the labels stay on their pixels).

    Returns a function (image, mask) -> (image, mask). Pass any other function with that signature as
    `TileDataset(..., transform=...)` to augment differently."""
    def apply(image, mask):
        if torch.rand(1) < a.hflip:                                   # augment.hflip: probability of a left-right flip
            image, mask = image.flip(-1), mask.flip(-1)
        if torch.rand(1) < a.vflip:                                   # augment.vflip: probability of an up-down flip
            image, mask = image.flip(-2), mask.flip(-2)
        if a.rot90:                                                   # 0, 90, 180 or 270 degrees, equally likely
            turns = int(torch.randint(0, 4, (1,)))
            image, mask = torch.rot90(image, turns, (-2, -1)), torch.rot90(mask, turns, (-2, -1))
        return image, mask
    return apply


def train_transform(a) -> Callable:
    """flip_rotate, then (each only if its `enabled` is true) the production-look effects on the image (haze, mosaic
    patches, shadows, colour, blur, noise: src/data/production_look.py), a random rescale and black edges
    (src/data/production_geometry.py). The black comes last: the server pads AFTER the image exists."""
    steps = [flip_rotate(a)]
    photometric = a.get("photometric")
    if photometric and photometric.get("enabled"):
        from src.data.production_look import production_look

        steps.append(production_look(photometric))
    from src.data.production_geometry import blank_edges, rescale

    for name, make in (("scale", rescale), ("edges", blank_edges)):
        if a.get(name) and a.get(name).get("enabled"):
            steps.append(make(a.get(name)))
    if len(steps) == 1:
        return steps[0]

    def apply(image, mask):
        for step in steps:
            image, mask = step(image, mask)
        return image, mask
    return apply


# ---------------------------------------------------------------------------------------------------------------------
# The dataset
# ---------------------------------------------------------------------------------------------------------------------

class TileDataset(Dataset):
    """Map-style dataset: len(ds) tiles, ds[i] -> (image, mask) tensors, (C, H, W) each, after `transform` if set.

    `augment=True` is the shortcut for `transform=train_transform(cfg.augment)`; use it for the training split only.
    `limit` keeps a random subset of that many tiles (the same subset for the same `seed`)."""

    def __init__(self, root: Path, split: str, cfg, augment: bool = False, limit: int | None = None, seed: int = 0,
                 transform: Callable | None = None):
        self.imgs = sorted((root / split / "images").glob("*.*"))
        if not self.imgs:
            raise FileNotFoundError(f"No images under {root / split / 'images'}")
        if limit and len(self.imgs) > limit:
            picked = np.random.default_rng(seed).choice(len(self.imgs), limit, replace=False)
            self.imgs = [self.imgs[i] for i in sorted(picked)]
        self.mask_dir, self.c = root / split / "masks", cfg.data
        self.transform = transform or (train_transform(cfg.augment) if augment else None)
        self.class_names = class_names(self.c)
        if self.c.get("classes"):
            check_class_ids(self)

    def __len__(self):
        return len(self.imgs)

    def image(self, i) -> np.ndarray:
        """(bands, H, W) float32: the first data.in_channels bands, divided by data.divide_by (255: values 0..1),
        then (only if data.mean is set) normalised with data.mean / data.std."""
        x = _read(self.imgs[i], self.c.in_channels).astype(np.float32) / float(self.c.divide_by)
        if self.c.mean is not None:
            mean = np.asarray(self.c.mean, np.float32)[:, None, None]
            std = np.asarray(self.c.std, np.float32)[:, None, None]
            x = (x - mean) / std
        return x

    def mask(self, i) -> np.ndarray:
        """(classes, H, W) float32, one binary channel per class."""
        ids = _read(self.mask_dir / self.imgs[i].name)[0]
        if self.c.get("classes"):
            return np.stack([np.isin(ids, list(class_ids)) for class_ids in self.c.classes.values()]).astype(np.float32)
        return (ids > 0)[None].astype(np.float32)

    def __getitem__(self, i):
        image, mask = torch.from_numpy(self.image(i)), torch.from_numpy(self.mask(i))
        return self.transform(image, mask) if self.transform else (image, mask)


# ---------------------------------------------------------------------------------------------------------------------
# Checks used by the dataset and by the data gates
# ---------------------------------------------------------------------------------------------------------------------

def check_class_ids(ds, n: int = CLASS_ID_SAMPLE_MASKS):
    """Fail loudly if none of the class ids occur (e.g. binary 0/255 masks with a class list): every target would
    silently be empty. Looks at `n` masks spread over the dataset."""
    picks = np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int)
    seen = set().union(*(np.unique(_read(ds.mask_dir / ds.imgs[i].name)[0]).tolist() for i in picks))
    wanted = {i for class_ids in ds.c.classes.values() for i in class_ids}
    if not seen & wanted:
        raise ValueError(f"None of the class ids {sorted(wanted)} occur in {len(picks)} sampled masks (values seen: "
                         f"{sorted(seen)[:12]}). Use data=buildings for binary masks, or a dataset made with "
                         f"`python -m src.data.prepare --mode labels`.")


def class_ratios(ds) -> np.ndarray:
    """(tiles, classes): the share of positive pixels per tile and class. Used by the data gates
    (src/gates/preflight.py)."""
    return np.array([ds.mask(i).mean((1, 2)) for i in range(len(ds))])
