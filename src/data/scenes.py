"""What a "scene" is, in ONE place, so the script that builds the frozen test set and the gate that checks it agree.

A crop file is named  <scene>_<y>_<x>.png :  the scene is the name without its last two numbers.
    aachen_10_0_417.png        -> scene aachen_10        (OEM: <region>_<n>, then the crop offsets)
    al_qurnah_5_0_0.png        -> scene al_qurnah_5      (a region name may itself contain "_")
    sgp-cbd_bugis_1920_640.png -> scene sgp-cbd_bugis    (a Singapore crop, cut into tiles at row 1920, col 640)
Images sit in a folder called `images` (train/images/, val/images/, images/); masks and manifests do not count.

No ClearML import at module level: tests and the creation script's --dry-run run without it.
"""
from __future__ import annotations

from pathlib import Path

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def scene_of(name: str) -> str:
    """The scene a crop file belongs to: the file name without extension and without its last two '_' parts."""
    return Path(name).stem.rsplit("_", 2)[0]


def image_files(paths) -> list[str]:
    """The paths that are images (an `images` folder somewhere above the file, a known image extension)."""
    return [str(p) for p in paths
            if "images" in Path(p).parts[:-1] and Path(p).suffix.lower() in IMAGE_EXT]


def scenes_of(paths) -> set[str]:
    return {scene_of(p) for p in image_files(paths)}


def find_leaks(train_val_paths, test_paths) -> dict:
    """Scenes present in BOTH the train/val files and the test files. Zero is the only acceptable number, so there is
    no threshold: `leaked` is True as soon as one scene is shared."""
    tv, te = scenes_of(train_val_paths), scenes_of(test_paths)
    shared = sorted(tv & te)
    return {"train_val_scenes": len(tv), "test_scenes": len(te), "shared_scenes": len(shared),
            "shared": shared, "leaked": len(shared) >= 1}


def dataset_files(dataset_id: str) -> list[str]:
    """File names inside a finalized ClearML Dataset, read from its metadata (nothing is downloaded)."""
    from clearml import Dataset

    return list(Dataset.get(dataset_id=dataset_id).list_files())


def folder_files(folder: str | Path) -> list[str]:
    """Same as dataset_files for a local folder (paths relative to it)."""
    root = Path(folder)
    return [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()]


def files_of(source: str) -> list[str]:
    """`source` is a local folder or a ClearML Dataset id."""
    return folder_files(source) if Path(source).is_dir() else dataset_files(source)
