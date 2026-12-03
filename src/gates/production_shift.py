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
  * With `--feature stats` the report also names WHICH colour numbers differ (`feature_gaps`), so a high score can be
    read as "less contrast, lighter darks" instead of one bare number.

Words used below:
  window      a --tile px square cut from a production image (only where every pixel is opaque)
  reference   the training split the model learns from (--split, train)
  baseline    the same test, training split vs its own val split: what "alike" looks like for this dataset
  shift score 0 = the two sets are mixed as much as chance, 1 = fully separated (src/gates/preflight.py)
  gap         for one colour number: how far the two sets' averages are apart, in standard deviations of that number

"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..common.clearml_utils import fail_gate
from .preflight import encoder_features, knn_interleaving, stats_features

# Reading the images
Image.MAX_IMAGE_PIXELS = None                # Chisel crops can be larger than PIL's default safety limit
EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
OPAQUE = 255                                 # alpha of a pixel inside the user's polygon
MIN_WINDOW_MEAN = 20.0                       # a window darker than this (of 255) is treated as black and skipped
FIRM_IMAGE_COUNT = 100                       # below this many independent images the production score is optimistic

# Reporting
SCORE_KEYS = ("shift_score", "shift_score_ref", "shift_score_cand")
STAT_NAMES = ("mean", "std", "p5", "p95")    # the blocks of stats_features, in its order; each has one number per channel
CHANNEL_NAMES = ("R", "G", "B")
# stat -> (what a positive gap reads as, what a negative gap reads as)
STAT_READING = {"mean": ("brighter", "darker"), "std": ("more contrast", "less contrast"),
                "p5": ("lighter darks", "darker darks"), "p95": ("brighter brights", "duller brights")}
GAPS_SHOWN = 5                               # rows of the "what differs" table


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
    height, width = rgba.shape[:2]
    origins = [(y, x) for y in range(0, height - tile + 1, tile) for x in range(0, width - tile + 1, tile)]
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
    files = list_images(folder)
    if not files:
        raise SystemExit(f"no PNG / JPEG / TIFF images in {folder}")

    rng, windows, used, skipped = np.random.default_rng(seed), [], 0, 0
    for path in files:
        rgba = np.array(Image.open(path).convert("RGBA"))
        from_this_image = opaque_windows(rgba, tile, per_image, rng)
        windows += from_this_image
        if from_this_image:
            used += 1
        else:
            skipped += 1                                      # no window fully inside the polygon, or all of them black
    if not windows:
        raise SystemExit(f"no fully opaque {tile} px window in any of the {len(files)} images in {folder}")

    keep = rng.permutation(len(windows))[:n]                  # windows from all the images together, then cut down to n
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
    """One row of numbers per image: 12 colour statistics (`stats`) or the pooled encoder features (`encoder`)."""
    return stats_features(ds) if kind == "stats" else encoder_features(ds, cfg)


# ---------------------------------------------------------------------------------------------------------------------
# Which colour numbers differ (the "what differs" table; `stats` features only)
# ---------------------------------------------------------------------------------------------------------------------

def stats_feature_names(n_channels: int = 3) -> list[str]:
    """['mean_R', 'mean_G', 'mean_B', 'std_R', ...]: the columns of stats_features, in its order."""
    channels = CHANNEL_NAMES if n_channels == 3 else [f"c{i}" for i in range(n_channels)]
    return [f"{stat}_{channel}" for stat in STAT_NAMES for channel in channels]


def feature_gaps(ref_features: np.ndarray, other_features: np.ndarray) -> dict:
    """For each `stats` number: how far the two sets' averages are apart, in standard deviations of that number.
    Positive = the other set (production) is higher. Both arrays are (images, 12): one row per image, one column per
    number. The spread is measured over both sets together, which is the scale knn_interleaving compares them on."""
    spread = np.vstack([ref_features, other_features]).std(0)
    spread = np.where(spread > 0, spread, 1.0)                # a number that never changes: gap 0, and no divide by zero
    gaps = (other_features.mean(0) - ref_features.mean(0)) / spread
    names = stats_feature_names(len(gaps) // len(STAT_NAMES))
    return {name: float(gap) for name, gap in zip(names, gaps)}


def gap_in_words(number: str, gap: float) -> str:
    """'std_B', -1.13 -> 'less contrast in B'."""
    stat, channel = number.split("_", 1)
    if_higher, if_lower = STAT_READING[stat]
    return f"{if_higher if gap > 0 else if_lower} in {channel}"


def largest_gaps(gaps: dict, how_many: int = GAPS_SHOWN) -> list[str]:
    """The names of the `how_many` numbers with the biggest gap, biggest first (either direction)."""
    return sorted(gaps, key=lambda name: -abs(gaps[name]))[:how_many]


def _print_gaps(split: str, gaps: dict) -> None:
    """The "what differs" table: the numbers furthest from the training split, with the baseline's gap beside them.
    `gaps` is {row name: feature_gaps(...)} and must contain "production"."""
    print(f"\n  what differs: each image is 12 colour numbers (mean, std, p5, p95 of R, G, B). Average gap from the "
          f"{split} split,")
    print(f"  in standard deviations of that number (+ = higher than {split}). The baseline column is what a normal "
          f"gap looks like here.")
    rows = list(gaps)                                         # the baseline first, then production: the printed order
    print(f"    {'number':8}" + "".join(f"{row:>16}" for row in rows) + "   reads as (production)")
    for number in largest_gaps(gaps["production"]):
        values = "".join(f"{gaps[row][number]:>+16.2f}" for row in rows)
        print(f"    {number:8}{values}   {gap_in_words(number, gaps['production'][number])}")


# ---------------------------------------------------------------------------------------------------------------------
# The local check (python -m src.gates.production_shift, and pipeline.py --prod-dir)
# ---------------------------------------------------------------------------------------------------------------------

def _encoder_config(data: str):
    """The Hydra config the encoder is built from (only needed for --feature encoder / both)."""
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[2] / "conf"), version_base=None):
        return compose("config", overrides=[f"data={data}", "clearml.enabled=false"])


def _print_scores(kind: str, split: str, scores: dict, warn_above: float) -> None:
    """The score table and the verdict. `scores` is {row name: knn_interleaving(...)} and must contain "production"."""
    print(f"\nfeatures: {kind}\n  {'':22}{'shift':>7}{'reference side':>17}{'other side':>13}")
    for name, row in scores.items():
        print(f"  {split + ' vs ' + name:<22}{row['shift_score']:>7.2f}{row['shift_score_ref']:>17.2f}"
              f"{row['shift_score_cand']:>13.2f}")
    score = scores["production"]["shift_score"]
    if score > warn_above:
        print("  -> " + f"production looks different from the training data (score above {warn_above})")
    else:
        print("  -> " + f"production looks like the training data (score at or under {warn_above})")


def compare_with_reference(kind: str, ref: ImageSet, others: dict, cfg, k: int) -> tuple[dict, dict]:
    """Every set in `others` against the reference, with one kind of features: (scores, gaps). The gaps are empty for
    `encoder` features, which have no readable names. Both dicts keep the order of `others`."""
    ref_features = features(kind, ref, cfg)
    other_features = {name: features(kind, ds, cfg) for name, ds in others.items()}
    scores = {name: knn_interleaving(ref_features, f, k) for name, f in other_features.items()}
    gaps = {name: feature_gaps(ref_features, f) for name, f in other_features.items()} if kind == "stats" else {}
    return scores, gaps


def run_check(prod_dir, root="data/oem_416", split="train", baseline_split="val", tile=416, n=300, per_image=8, k=10,
              feature="stats", data="oem_road", divide_by=255.0, seed=0, warn_above=0.5, out=None) -> dict:
    """Print the report and return it: {"production_windows", "production_images", "stats"/"encoder":
    {"<split> (baseline)": scores, "production": scores}, "stats_gaps": {row: {number: gap}} (stats only),
    "max_production_shift": the highest production score over the feature kinds used}."""
    root = Path(root)
    prod, used, skipped = production_set(Path(prod_dir), tile, n, per_image, seed)
    ref = split_set(root, split, n, seed, divide_by)
    # what the reference is compared with, in the order the report prints: the baseline first, production last
    others = {}
    if baseline_split:
        others[f"{baseline_split} (baseline)"] = split_set(root, baseline_split, n, seed, divide_by)
    others["production"] = prod
    print(f"reference : {len(ref)} tiles of {root}/{split}\n"
          f"production: {len(prod)} windows of {tile} px from {used} images ({skipped} skipped: no fully opaque window)")
    if used < FIRM_IMAGE_COUNT:
        print(f"WARNING   : only {used} independent images. Windows from one image look alike, so the production score "
              "is optimistic; use 100 or more images for a firm number.")

    cfg = _encoder_config(data) if feature != "stats" else None
    result = {"reference": f"{root}/{split}", "tile": tile, "k": k, "production_windows": len(prod),
              "production_images": used}
    for kind in (["stats", "encoder"] if feature == "both" else [feature]):
        scores, gaps = compare_with_reference(kind, ref, others, cfg, k)
        _print_scores(kind, split, scores, warn_above)
        result[kind] = {name: {key: row[key] for key in SCORE_KEYS} for name, row in scores.items()}
        if gaps:
            _print_gaps(split, gaps)
            result["stats_gaps"] = gaps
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

    if (pc.get("clearml_dataset_id") or pc.get("dir")) and \
            (local := offline.dataset_folder(pc.get("clearml_dataset_id"), pc.get("dir"))):
        return local
    if dataset_id := pc.get("clearml_dataset_id"):
        from clearml import Dataset as ClearMLDataset

        return Path(ClearMLDataset.get(dataset_id=dataset_id).get_local_copy())
    if pc.get("dir"):
        return Path(pc.dir)
    raise SystemExit("domain_check compares training with PRODUCTION, so it needs production images: set "
                     "preflight.production.clearml_dataset_id (or preflight.production.dir)")


def _report_to_clearml(reporter, scores: dict, gaps: dict, used: int, windows: int) -> None:
    """Every number of the gate as a ClearML scalar: the scores, the colour gaps, and how much production data there
    was. `scalar` draws it in the Scalars tab, `single` puts it in the task's single-value table."""
    flat = {"production_images": float(used), "production_windows": float(windows)}
    for name, row in scores.items():
        flat.update({f"{name}/{key}": value for key, value in row.items() if isinstance(value, (int, float))})
    for name, row in gaps.items():
        flat.update({f"gap/{name}/{number}": gap for number, gap in row.items()})
    for key, value in flat.items():
        reporter.scalar("domain/production", key, value, 0)
        reporter.single(f"domain/{key}", value)


def gate_production(cfg, task, reporter, root: Path, out_dir: Path) -> dict:
    """The domain gate of the pipeline: does production look like the training split? Fails the Task (exit 2) when the
    production shift score is above preflight.domain_shift.max_shift and the mode is `gate`. The train-vs-val score is
    logged next to it as the baseline. Needs no production labels."""
    preflight_cfg = cfg.preflight
    shift_cfg = cfg.preflight.domain_shift
    production_cfg = cfg.preflight.production

    prod, used, skipped = production_set(production_folder(production_cfg), production_cfg.tile, production_cfg.n,
                                         production_cfg.per_image, cfg.seed)
    ref = split_set(root, preflight_cfg.reference_split, production_cfg.n, cfg.seed, cfg.data.divide_by)
    base = split_set(root, preflight_cfg.candidate_split, production_cfg.n, cfg.seed, cfg.data.divide_by)
    print(f"[domain] {len(ref)} tiles of {preflight_cfg.reference_split}, {len(prod)} production windows from {used} "
          f"images ({skipped} skipped)")

    feats = (lambda ds: encoder_features(ds, cfg)) if shift_cfg.feature == "encoder" else stats_features
    ref_features, prod_features, base_features = feats(ref), feats(prod), feats(base)
    baseline_name = f"{preflight_cfg.candidate_split}_baseline"
    scores = {"production": knn_interleaving(ref_features, prod_features, shift_cfg.k),
              baseline_name: knn_interleaving(ref_features, base_features, shift_cfg.k)}
    # which colour numbers differ (stats only: an encoder feature has no readable name)
    gaps = ({"production": feature_gaps(ref_features, prod_features),
             baseline_name: feature_gaps(ref_features, base_features)} if shift_cfg.feature == "stats" else {})
    _report_to_clearml(reporter, scores, gaps, used, len(prod))

    # the verdict: only the production score decides, the baseline is logged beside it to read that score against
    shift = scores["production"]["shift_score"]
    violations = [f"production shift_score {shift:.3f} > {shift_cfg.max_shift}"] if shift > shift_cfg.max_shift else []
    if used < FIRM_IMAGE_COUNT:
        print(f"[domain] WARNING: only {used} independent production images; the score is optimistic below about 100")
    result = {"mode": shift_cfg.mode, "passed": not violations, "violations": violations, "scores": scores,
              "gaps": gaps, "production_images": used}
    reporter.scalar("domain/production", "passed", float(not violations), 0)
    (out_dir / "domain_check.json").write_text(json.dumps(result, indent=2))
    if task is not None:
        task.upload_artifact("domain_check", artifact_object=result)
    print(f"[domain] production vs {preflight_cfg.reference_split}: shift {shift:.3f} "
          f"(baseline {preflight_cfg.candidate_split}: {scores[baseline_name]['shift_score']:.3f}) "
          f"passed={not violations}")
    if gaps:
        _print_gaps(preflight_cfg.reference_split, gaps)
    if violations and shift_cfg.mode == "gate":
        fail_gate(task, "domain_gate", "; ".join(violations))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prod-dir", required=True, help="folder of production images (no masks needed)")
    parser.add_argument("--root", default="data/oem_416", help="prepared dataset: <root>/<split>/images/")
    parser.add_argument("--split", default="train", help="the reference split (what the model learns from)")
    parser.add_argument("--baseline-split", default="val", help="its own split used as the baseline (use '' to skip)")
    parser.add_argument("--tile", type=int, default=416, help="window size in pixels; the same as the training crops")
    parser.add_argument("--n", type=int, default=300, help="tiles per side")
    parser.add_argument("--per-image", type=int, default=8, help="at most this many windows from one production image")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--feature", choices=["stats", "encoder", "both"], default="stats")
    parser.add_argument("--data", default="oem_road", help="data config used to build the encoder (only for --feature encoder/both)")
    parser.add_argument("--divide-by", type=float, default=255.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warn-above", type=float, default=0.5, help="flag a production score above this")
    parser.add_argument("--out", default=None, help="write the result json here")
    args = parser.parse_args()
    # by name, so the order of run_check's parameters cannot be got wrong here
    run_check(args.prod_dir, root=args.root, split=args.split, baseline_split=args.baseline_split, tile=args.tile,
              n=args.n, per_image=args.per_image, k=args.k, feature=args.feature, data=args.data,
              divide_by=args.divide_by, seed=args.seed, warn_above=args.warn_above, out=args.out)


if __name__ == "__main__":
    main()
