"""Does PRODUCTION look like the training data? Domain-shift check of a training split against a folder of production images.

  python -m src.gates.production_shift --prod-dir <folder of production images> --root data/oem_416 [--split train]
                                       [--tile 416] [--n 300] [--per-image 8] [--feature stats|encoder|both] [--out result.json]

The gate in preflight.py compares a dataset's train and val splits, so it can only say the dataset is consistent with
itself. This command uses the same test (`knn_interleaving`, see docs/GATES_EXPLAINED.md) with the production images as
the candidate side. Production images need no labels. It runs on your own machine: nothing is uploaded.

  * The production images may be any size, PNG / JPEG / TIFF. Transparent pixels (alpha 0, the area outside a drawn
    polygon) are never used: only windows fully inside the opaque area are cut, `--tile` px square (match the training crops).
  * The baseline is the training split against the dataset's own val split, so the production score has something to be
    read against: a 0.7 means little unless the baseline is 0.3.
  * Windows cut from one image look alike. `--per-image` caps them, and the report says how many independent images were
    used: under about 100 images the production score is optimistic.

Words used below:
  window      a --tile px square cut from a production image (only where every pixel is opaque)
  reference   the training split the model learns from (--split, train)
  baseline    the same test, training split vs its own val split: what "alike" looks like for this dataset
  shift score 0 = the two sets are mixed as much as chance, 1 = fully separated (src/gates/preflight.py)

"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..common.clearml_utils import fail_gate
from .preflight import encoder_features, knn_interleaving, stats_features

Image.MAX_IMAGE_PIXELS = None                # Chisel crops can be larger than PIL's default safety limit
EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
OPAQUE = 255                                 # alpha of a pixel inside the user's polygon
MIN_WINDOW_MEAN = 20.0                       # a window darker than this (of 255) is treated as black and skipped
FIRM_IMAGE_COUNT = 100                       # below this many independent images the production score is optimistic
SCORE_KEYS = ("shift_score", "shift_score_ref", "shift_score_cand")


class ImageSet:
    """The minimum the feature functions of preflight.py need from a dataset: len(), .image(i) as float CHW 0..1, .c.in_channels."""

    class c:
        in_channels = 3

    def __init__(self, images: list[np.ndarray]):
        self.images = images

    def __len__(self) -> int:
        return len(self.images)

    def image(self, i: int) -> np.ndarray:
        return self.images[i]


# ---------------------------------------------------------------------------------------------------------------------
# The two image sets
# ---------------------------------------------------------------------------------------------------------------------

def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)


def opaque_windows(rgba: np.ndarray, tile: int, per_image: int, rng: np.random.Generator,
                   min_mean: float = MIN_WINDOW_MEAN) -> list[np.ndarray]:
    """Up to `per_image` windows of tile x tile px, as float CHW 0..1. A window is used only if every pixel is opaque
    (alpha 255) and it is not black (mean above `min_mean` of 255)."""
    h, w = rgba.shape[:2]
    origins = [(y, x) for y in range(0, h - tile + 1, tile) for x in range(0, w - tile + 1, tile)]
    rng.shuffle(origins)
    windows = []
    for y, x in origins:
        window = rgba[y:y + tile, x:x + tile]
        if (window[..., 3] == OPAQUE).all() and window[..., :3].mean() > min_mean:
            windows.append(window[..., :3].astype(np.float32).transpose(2, 0, 1) / 255.0)
            if len(windows) == per_image:
                break
    return windows


def production_set(folder: Path, tile: int, n: int, per_image: int, seed: int) -> tuple[ImageSet, int, int]:
    """(windows, number of images that gave at least one window, number of images skipped)."""
    rng, windows, used, skipped = np.random.default_rng(seed), [], 0, 0
    files = list_images(folder)
    if not files:
        raise SystemExit(f"no PNG / JPEG / TIFF images in {folder}")
    for f in files:
        got = opaque_windows(np.array(Image.open(f).convert("RGBA")), tile, per_image, rng)
        windows += got
        used, skipped = used + bool(got), skipped + (not got)
    if not windows:
        raise SystemExit(f"no fully opaque {tile} px window in any of the {len(files)} images in {folder}")
    keep = rng.permutation(len(windows))[:n]
    return ImageSet([windows[i] for i in keep]), used, skipped


def split_set(root: Path, split: str, n: int, seed: int, divide_by: float) -> ImageSet:
    """n random tiles of <root>/<split>/images/, scaled like TileDataset.image (first 3 bands / divide_by)."""
    files = list_images(root / split / "images")
    if not files:
        raise SystemExit(f"no images under {root / split / 'images'}")
    pick = np.random.default_rng(seed).permutation(len(files))[:n]
    return ImageSet([np.array(Image.open(files[i]).convert("RGB")).astype(np.float32).transpose(2, 0, 1) / divide_by
                     for i in pick])


def features(kind: str, ds, cfg):
    return stats_features(ds) if kind == "stats" else encoder_features(ds, cfg)


# ---------------------------------------------------------------------------------------------------------------------
# The local check (python -m src.gates.production_shift, and pipeline.py --prod-dir)
# ---------------------------------------------------------------------------------------------------------------------

def _encoder_config(data: str):
    """The Hydra config the encoder is built from (only needed for --feature encoder / both)."""
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[2] / "conf"), version_base=None):
        return compose("config", overrides=[f"data={data}", "clearml.enabled=false"])


def _print_scores(kind: str, split: str, rows: dict, warn_above: float) -> None:
    print(f"\nfeatures: {kind}\n  {'':22}{'shift':>7}{'reference side':>17}{'other side':>13}")
    for name, sc in rows.items():
        print(f"  {split + ' vs ' + name:<22}{sc['shift_score']:>7.2f}{sc['shift_score_ref']:>17.2f}"
              f"{sc['shift_score_cand']:>13.2f}")
    score = rows["production"]["shift_score"]
    if score > warn_above:
        print("  -> " + f"production looks different from the training data (score above {warn_above})")
    else:
        print("  -> " + f"production looks like the training data (score at or under {warn_above})")


def run_check(prod_dir, root="data/oem_416", split="train", baseline_split="val", tile=416, n=300, per_image=8, k=10,
              feature="stats", data="oem_road", divide_by=255.0, seed=0, warn_above=0.5, out=None) -> dict:
    """Print the report and return it: {"production_windows", "production_images", "stats"/"encoder":
    {"<split> (baseline)": scores, "production": scores}, "max_production_shift": the highest production score over
    the feature kinds used}."""
    root = Path(root)
    prod, used, skipped = production_set(Path(prod_dir), tile, n, per_image, seed)
    ref = split_set(root, split, n, seed, divide_by)
    base = split_set(root, baseline_split, n, seed, divide_by) if baseline_split else None
    print(f"reference : {len(ref)} tiles of {root}/{split}\n"
          f"production: {len(prod)} windows of {tile} px from {used} images ({skipped} skipped: no fully opaque window)")
    if used < FIRM_IMAGE_COUNT:
        print(f"WARNING   : only {used} independent images. Windows from one image look alike, so the production score "
              "is optimistic; use 100 or more images for a firm number.")

    cfg = _encoder_config(data) if feature != "stats" else None
    result = {"reference": f"{root}/{split}", "tile": tile, "k": k, "production_windows": len(prod),
              "production_images": used}
    for kind in (["stats", "encoder"] if feature == "both" else [feature]):
        f_ref, f_prod = features(kind, ref, cfg), features(kind, prod, cfg)
        rows = {"production": knn_interleaving(f_ref, f_prod, k)}
        if base is not None:
            rows = {f"{baseline_split} (baseline)": knn_interleaving(f_ref, features(kind, base, cfg), k), **rows}
        _print_scores(kind, split, rows, warn_above)
        result[kind] = {name: {key: sc[key] for key in SCORE_KEYS} for name, sc in rows.items()}
    result["max_production_shift"] = max(result[kind]["production"]["shift_score"]
                                         for kind in ("stats", "encoder") if kind in result)
    print("\n0 = mixed as much as chance, 1 = fully separated. Read the production score against the baseline, "
          "not on its own.")
    if out:
        Path(out).write_text(json.dumps(result, indent=2))
        print(f"written {out}")
    return result


# ---------------------------------------------------------------------------------------------------------------------
# The pipeline's domain gate (src/gates/domain_check.py)
# ---------------------------------------------------------------------------------------------------------------------

def production_folder(pc) -> Path:
    """The folder of production images: a ClearML Dataset (preflight.production.clearml_dataset_id) or a local dir.
    With CHISEL_OFFLINE set: a local copy of the Dataset (src/common/offline.py)."""
    from ..common import offline

    if offline.mode() and (pc.get("clearml_dataset_id") or pc.get("dir")):
        return offline.local_dataset(pc.get("clearml_dataset_id"), pc.get("dir"))
    if dataset_id := pc.get("clearml_dataset_id"):
        from clearml import Dataset as ClearMLDataset

        return Path(ClearMLDataset.get(dataset_id=dataset_id).get_local_copy())
    if pc.get("dir"):
        return Path(pc.dir)
    raise SystemExit("domain_check compares training with PRODUCTION, so it needs production images: set "
                     "preflight.production.clearml_dataset_id (or preflight.production.dir)")


def gate_production(cfg, task, reporter, root: Path, out_dir: Path) -> dict:
    """The domain gate of the pipeline: does production look like the training split? Fails the Task (exit 2) when the
    production shift score is above preflight.domain_shift.max_shift and the mode is `gate`. The train-vs-val score is
    logged next to it as the baseline. Needs no production labels."""
    p, d, pc = cfg.preflight, cfg.preflight.domain_shift, cfg.preflight.production
    prod, used, skipped = production_set(production_folder(pc), pc.tile, pc.n, pc.per_image, cfg.seed)
    ref = split_set(root, p.reference_split, pc.n, cfg.seed, cfg.data.divide_by)
    base = split_set(root, p.candidate_split, pc.n, cfg.seed, cfg.data.divide_by)
    print(f"[domain] {len(ref)} tiles of {p.reference_split}, {len(prod)} production windows from {used} images "
          f"({skipped} skipped)")

    feats = (lambda ds: encoder_features(ds, cfg)) if d.feature == "encoder" else stats_features
    f_ref = feats(ref)
    baseline_name = f"{p.candidate_split}_baseline"
    scores = {"production": knn_interleaving(f_ref, feats(prod), d.k),
              baseline_name: knn_interleaving(f_ref, feats(base), d.k)}

    flat = {"production_images": float(used), "production_windows": float(len(prod))}
    for name, sc in scores.items():
        flat.update({f"{name}/{key}": value for key, value in sc.items() if isinstance(value, (int, float))})
    for key, value in flat.items():
        reporter.scalar("domain/production", key, value, 0)
        reporter.single(f"domain/{key}", value)

    shift = scores["production"]["shift_score"]
    violations = [f"production shift_score {shift:.3f} > {d.max_shift}"] if shift > d.max_shift else []
    if used < FIRM_IMAGE_COUNT:
        print(f"[domain] WARNING: only {used} independent production images; the score is optimistic below about 100")
    result = {"mode": d.mode, "passed": not violations, "violations": violations, "scores": scores,
              "production_images": used}
    reporter.scalar("domain/production", "passed", float(not violations), 0)
    (out_dir / "domain_check.json").write_text(json.dumps(result, indent=2))
    if task is not None:
        task.upload_artifact("domain_check", artifact_object=result)
    print(f"[domain] production vs {p.reference_split}: shift {shift:.3f} (baseline {p.candidate_split}: "
          f"{scores[baseline_name]['shift_score']:.3f}) passed={not violations}")
    if violations and d.mode == "gate":
        fail_gate(task, "domain_gate", "; ".join(violations))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prod-dir", required=True, help="folder of production images (no masks needed)")
    ap.add_argument("--root", default="data/oem_416", help="prepared dataset: <root>/<split>/images/")
    ap.add_argument("--split", default="train", help="the reference split (what the model learns from)")
    ap.add_argument("--baseline-split", default="val", help="its own split used as the baseline (use '' to skip)")
    ap.add_argument("--tile", type=int, default=416, help="window size in pixels; the same as the training crops")
    ap.add_argument("--n", type=int, default=300, help="tiles per side")
    ap.add_argument("--per-image", type=int, default=8, help="at most this many windows from one production image")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--feature", choices=["stats", "encoder", "both"], default="stats")
    ap.add_argument("--data", default="oem_road", help="data config used to build the encoder (only for --feature encoder/both)")
    ap.add_argument("--divide-by", type=float, default=255.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warn-above", type=float, default=0.5, help="flag a production score above this")
    ap.add_argument("--out", default=None, help="write the result json here")
    a = ap.parse_args()
    run_check(a.prod_dir, a.root, a.split, a.baseline_split, a.tile, a.n, a.per_image, a.k, a.feature, a.data,
              a.divide_by, a.seed, a.warn_above, a.out)


if __name__ == "__main__":
    main()
