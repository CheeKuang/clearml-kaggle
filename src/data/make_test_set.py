"""Build the FROZEN TEST SET: whole scenes that no model ever trained or early-stopped on, with one BINARY mask per class.

  # 1. look first: reads the sources, checks for leaks, writes NOTHING, creates NOTHING in ClearML
  python -m src.data.make_test_set --oem-src data/OpenEarthMap_wo_xBD --singapore-dir data/singapore_labelled \
      --against e74887ff0d2e48879d8fb83a935f51c5 --dry-run
  # 2. write the folder (still nothing in ClearML), look at it
  python -m src.data.make_test_set ... --out data/test_frozen
  # 3. create the ClearML Dataset (tags frozen, test), finalize it, print its id -> data.clearml_test_dataset_id
  python -m src.data.make_test_set ... --out data/test_frozen --upload

Sources (use one or both):
  A  --oem-src      <src>/<region>/images/<scene>.tif + labels/<scene>.tif (OEM ids), the regions in --regions
                    (default: the 5 that prepare_oem skipped: they are in neither train nor val). Each scene is kept WHOLE,
                    resampled to --gsd (0.6 m, what Chisel sends), never cut into crops.
  B  --singapore-dir  <dir>/images/<id>.png, <dir>/masks/<class>/<id>.png for building, road, water, vegetation (any value > 0
                    is the class) and <dir>/tiles.csv (id,crop,row,col: the file data/singapore/tiles.csv). Every image in
                    images/ needs all four masks: what you want in the test set is what is in that folder.

  C  --from-oem416  <root>/{val,train}/images + masks of a prepared oem_416 folder. `--n-regions` WHOLE regions are chosen at random
                    (`--seed`, default 42) from `--pool val` (default: no existing model trained on val regions). No OEM download.
                    The crops stay 416 px, named <scene>_<y>_<x>.png, all crops of a chosen scene. The leak check runs against the
                    rest of the folder, so do not pass --against. Models early-stopped and thresholded on these regions have seen
                    them through that, so scores are slightly optimistic until train/val are rebuilt without them.

Output (this is also the layout of the ClearML Dataset):
  <out>/images/<scene>_<y>_<x>.png            RGB, uint8
  <out>/masks/<class>/<scene>_<y>_<x>.png     uint8, 255 = the class, 0 = anything else
  <out>/manifest.json                         sources, class definitions, sizes, pixel shares, commit
BINARY on purpose: the server runs one binary model per class, so each class is judged on its own mask. The class
definitions are read from conf/data/oem_<class>.yaml (vegetation = trees only, oem_vegetation_tree), not typed here.
One consequence: in OEM, id 0 "unlabeled" ends up as 0 (not the class) in every mask; its pixel count per scene is in the manifest.

--against is what train/val are made of: a ClearML Dataset id or a local folder. The script refuses (exit code 2) when a
scene of the test set is in it. src/gates/leakage_check.py repeats that check inside the pipeline.

What run() does, in order:
  1. Check the sources and the flags (a source is required; --against or --from-oem416, not both).
  2. List the test scenes by NAME only, and check none of them is in --against (exit 2 on a leak, nothing written).
  3. Read every scene, make its binary masks, write images/ and masks/<class>/ (not with --dry-run).
  4. Write manifest.json; with --upload, create and finalize the ClearML Dataset.

Words used below:
  scene      one whole source image (src/data/scenes.py): aachen_10, sgp-cbd_bugis; a crop is a piece of one
  leak       a scene that is in the test set AND in train/val: the model has seen it, so its test score is not honest
  source A/B/C   OEM GeoTIFFs (--oem-src), labelled Singapore tiles (--singapore-dir), a prepared oem_416 (--from-oem416)

"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import date
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from PIL import Image

from ..common.envinfo import git_state
from .prepare_oem import read_tile, region_of, resample
from .scenes import files_of, find_leaks, scene_of

ROOT = Path(__file__).resolve().parents[2]
CLASS_CONFIGS = {"building": "oem_building", "road": "oem_road", "water": "oem_water",
                 "vegetation": "oem_vegetation_tree"}
DEFAULT_REGIONS = ["khartoum", "paris", "rio", "shanghai", "vegas"]   # the regions prepare_oem skipped (too small for 416)
SOURCES = ("oem", "singapore", "oem416")
LEAK_EXIT_CODE = 2                           # a gate was violated, as in src/common/clearml_utils.fail_gate
PLAUSIBLE_GSD_M = (0.05, 2.0)
MASK_ON = 255                                # the value of "this pixel is the class" in a written mask


# ---------------------------------------------------------------------------------------------------------------------
# Class definitions and masks
# ---------------------------------------------------------------------------------------------------------------------

def class_ids() -> dict[str, list[int]]:
    """{class: OEM ids that count as the class}, read from conf/data so the definition lives in one place."""
    ids = {}
    for name, config in CLASS_CONFIGS.items():
        classes = OmegaConf.to_container(OmegaConf.load(ROOT / "conf" / "data" / f"{config}.yaml").classes)
        ids[name] = [int(i) for i in classes[name]]
    return ids


def binary_masks(labels: np.ndarray, ids: dict[str, list[int]]) -> dict[str, np.ndarray]:
    """One uint8 mask per class: 255 where the OEM id is one of the class's ids, else 0."""
    return {name: np.isin(labels, class_ids_).astype(np.uint8) * MASK_ON for name, class_ids_ in ids.items()}


# ---------------------------------------------------------------------------------------------------------------------
# Source A: whole OEM scenes
# ---------------------------------------------------------------------------------------------------------------------

def oem_names(src: Path, regions: list[str]) -> list[str]:
    """Scene file names of source A, from the folder listing only (no raster is read)."""
    names = []
    for region in regions:
        folder = src / region / "images"
        if not folder.is_dir():
            have = sorted(p.name for p in src.iterdir() if p.is_dir()) if src.is_dir() else []
            raise SystemExit(f"region {region!r} not found: no folder {folder}. Regions in {src}: {have[:30]}")
        names += [f"{p.stem}_0_0.png" for p in sorted(folder.glob("*.tif"))
                  if (p.parent.parent / "labels" / p.name).exists()]
    return names


def oem_scenes(src: Path, regions: list[str], gsd: float, ids: dict[str, list[int]]):
    """Source A: each scene whole, resampled to `gsd` m/px (INTER_AREA down / LINEAR up for the image, nearest for
    the ids)."""
    for region in regions:
        for img_path in sorted((src / region / "images").glob("*.tif")):
            lab_path = img_path.parent.parent / "labels" / img_path.name
            if not lab_path.exists():
                continue
            img, lab, source_gsd = read_tile(img_path, lab_path)
            if not PLAUSIBLE_GSD_M[0] < source_gsd < PLAUSIBLE_GSD_M[1]:
                raise SystemExit(f"{img_path.name}: pixel size {source_gsd:.4f} m is not plausible: check the georeference")
            factor = source_gsd / gsd
            img, lab = resample(img, factor, nearest=False), resample(lab, factor, nearest=True)
            yield {"name": f"{img_path.stem}_0_0", "image": img, "masks": binary_masks(lab, ids), "source": "oem",
                   "region": region, "scene": img_path.stem, "source_gsd_m": round(source_gsd, 3),
                   "unlabeled_px": int((lab == 0).sum())}


# ---------------------------------------------------------------------------------------------------------------------
# Source B: labelled Singapore tiles
# ---------------------------------------------------------------------------------------------------------------------

def singapore_rows(folder: Path, classes: list[str]) -> list[dict]:
    """Source B: the tiles in <folder>/images, each with its tiles.csv row and its four masks (all four, or an error)."""
    rows = {r["id"]: r for r in csv.DictReader(open(folder / "tiles.csv"))}
    ids = sorted(p.stem for p in (folder / "images").glob("*.png"))
    unknown = [i for i in ids if i not in rows]
    missing = [f"masks/{c}/{i}.png" for i in ids for c in classes if not (folder / "masks" / c / f"{i}.png").exists()]
    if unknown or missing or not ids:
        raise SystemExit("Singapore folder is not usable: "
                         + (f"no images in {folder / 'images'}; " if not ids else "")
                         + (f"{len(unknown)} image(s) not listed in tiles.csv, e.g. {unknown[:3]}; " if unknown else "")
                         + (f"{len(missing)} mask(s) missing, e.g. {missing[:3]}" if missing else ""))
    return [{**rows[i], "name": f"sgp-{Path(rows[i]['crop']).stem}_{rows[i]['row']}_{rows[i]['col']}"} for i in ids]


def singapore_scenes(folder: Path, classes: list[str]):
    for r in singapore_rows(folder, classes):
        img = np.array(Image.open(folder / "images" / f"{r['id']}.png").convert("RGB"))
        masks = {c: (np.array(Image.open(folder / "masks" / c / f"{r['id']}.png")) > 0).astype(np.uint8) * MASK_ON
                 for c in classes}
        bad = [c for c, m in masks.items() if m.shape != img.shape[:2]]
        if bad:
            raise SystemExit(f"{r['id']}: mask size differs from the image for {bad}")
        yield {"name": r["name"], "image": img, "masks": masks, "source": "singapore",
               "scene": f"sgp-{Path(r['crop']).stem}", "tile": r["id"]}


# ---------------------------------------------------------------------------------------------------------------------
# Source C: whole regions of a prepared oem_416 folder
# ---------------------------------------------------------------------------------------------------------------------

def oem416_files(root: Path, pool: str) -> list[Path]:
    return sorted((root / pool / "images").glob("*.png"))


def pick_regions(root: Path, pool: str, n: int, seed: int) -> list[str]:
    """`n` regions chosen at random (numpy default_rng(seed)) from the whole regions found in <root>/<pool>/. Whole
    regions, never single crops: crops of one scene look alike, so splitting a scene between train and test leaks."""
    regions = sorted({region_of(scene_of(p.name)) for p in oem416_files(root, pool)})
    if not 1 <= n <= len(regions):
        raise SystemExit(f"--n-regions {n}: {root / pool} has {len(regions)} regions")
    return sorted(np.random.default_rng(seed).choice(regions, n, replace=False).tolist())


def oem416_scenes(root: Path, pool: str, regions: list[str], ids: dict[str, list[int]]):
    """Source C: the 416 px crops of the chosen regions of an already prepared oem_416 folder (masks hold the OEM ids)."""
    for img_path in oem416_files(root, pool):
        scene = scene_of(img_path.name)
        if region_of(scene) not in regions:
            continue
        lab = np.array(Image.open(root / pool / "masks" / img_path.name))
        yield {"name": img_path.stem, "image": np.array(Image.open(img_path).convert("RGB")),
               "masks": binary_masks(lab, ids), "source": "oem416", "region": region_of(scene), "scene": scene,
               "unlabeled_px": int((lab == 0).sum())}


# ---------------------------------------------------------------------------------------------------------------------
# The steps of run()
# ---------------------------------------------------------------------------------------------------------------------

def write_scene(out: Path, s: dict) -> None:
    Image.fromarray(s["image"]).save(out / "images" / f"{s['name']}.png")
    for c, m in s["masks"].items():
        Image.fromarray(m).save(out / "masks" / c / f"{s['name']}.png")


def _check_sources(oem_src, singapore_dir, against, from_oem416) -> None:
    """Step 1."""
    if not oem_src and not singapore_dir and not from_oem416:
        raise SystemExit("give a source: --oem-src (A), --singapore-dir (B) and/or --from-oem416 (C)")
    if from_oem416 and against:
        raise SystemExit("--against and --from-oem416 do not combine: the test crops come FROM that dataset, so the "
                         "leak check is made against the rest of the folder (everything except the chosen regions)")
    if not from_oem416 and not against:
        raise SystemExit("--against is required (a ClearML Dataset id or a local folder: what train/val are made of)")


def _planned_names(oem_src, singapore_dir, against, regions, classes, from_oem416, pool, n_regions, seed):
    """Step 2a: the file names of every planned test image (no raster read), the oem_416 regions chosen (source C),
    and the files to check them against (what train/val are made of)."""
    names = oem_names(Path(oem_src), regions) if oem_src else []
    names += [f"{r['name']}.png" for r in singapore_rows(Path(singapore_dir), classes)] if singapore_dir else []
    if not from_oem416:
        return names, [], files_of(against)

    root = Path(from_oem416)
    chosen = pick_regions(root, pool, n_regions, seed)
    picked = [p for p in oem416_files(root, pool) if region_of(scene_of(p.name)) in chosen]
    names += [p.name for p in picked]
    own = {f"{pool}/{kind}/{p.name}" for p in picked for kind in ("images", "masks")}
    against_files = [f for f in files_of(str(root)) if f not in own]          # train + the regions that stay in val
    print(f"[test set] {seed=}: {len(chosen)} of the {pool} regions chosen at random: {chosen}", flush=True)
    if pool != "val":
        print(f"[test set] WARNING: pool={pool!r}. Models already trained on {pool} regions HAVE SEEN these scenes: "
              f"do not use this set to compare them. Only models trained without these regions can be tested on it.",
              flush=True)
    return names, chosen, against_files


def _stop_on_leak(against_files, names) -> None:
    """Step 2b: one shared scene is a leak (no threshold)."""
    leaks = find_leaks(against_files, [f"images/{n}" for n in names])
    print(f"[test set] {leaks['test_scenes']} scene(s) planned; {leaks['train_val_scenes']} scenes in --against; "
          f"{leaks['shared_scenes']} shared", flush=True)
    if leaks["leaked"]:
        print(f"LEAK: {leaks['shared_scenes']} scene(s) are already in train/val: {leaks['shared'][:10]}. "
              f"They cannot be in the frozen test set. Nothing was written.", flush=True)
        raise SystemExit(LEAK_EXIT_CODE)


def _read_and_write(scene_iter, out_dir: Path, classes: list[str], dry_run: bool):
    """Step 3: read every scene, count its class pixels, write it (not with dry_run).
    Returns (scene records without the pixels, class pixel share, images per source)."""
    if not dry_run:
        for c in classes:
            (out_dir / "masks" / c).mkdir(parents=True)
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
    scenes, positive, total = [], {c: 0 for c in classes}, 0
    for s in scene_iter:
        h, w = s["image"].shape[:2]
        total += h * w
        for c, m in s["masks"].items():
            positive[c] += int((m > 0).sum())
        scenes.append({k: v for k, v in s.items() if k not in ("image", "masks")} | {"height": h, "width": w})
        if not dry_run:
            write_scene(out_dir, s)
    share = {c: round(positive[c] / max(1, total), 5) for c in classes}
    empty = [c for c in classes if positive[c] == 0]
    by_source = {src: sum(1 for x in scenes if x["source"] == src) for src in SOURCES}
    print(f"[test set] {len(scenes)} images ({by_source}), {total / 1e6:.1f} M pixels; class pixel share {share}",
          flush=True)
    if empty:
        print(f"[test set] WARNING: no pixel of {empty} in the whole test set: their IoU cannot be measured", flush=True)
    return scenes, share, by_source


def _upload(out_dir: Path, name: str, project: str) -> str:
    """Step 4b: create, upload and finalize the ClearML Dataset. Returns its id."""
    from clearml import Dataset

    print(f"[test set] creating ClearML Dataset {name!r} in project {project!r} (tags frozen, test) ...", flush=True)
    ds = Dataset.create(dataset_project=project, dataset_name=name, dataset_tags=["frozen", "test"])
    ds.add_files(path=str(out_dir))
    ds.upload()
    ds.finalize()                            # read-only from now on
    print(f"test dataset id: {ds.id}\n  -> --param data.clearml_test_dataset_id={ds.id}", flush=True)
    return ds.id


def run(oem_src: str | None, singapore_dir: str | None, against: str | None, out: str, regions: list[str] | None = None,
        gsd: float = 0.6, dry_run: bool = False, upload: bool = False, name: str = "oem-sgp-test-frozen",
        project: str = "chisel-segmentation", from_oem416: str | None = None, pool: str = "val", n_regions: int = 4,
        seed: int = 42) -> dict:
    """Build the frozen test set (the four steps are listed at the top of this file). Returns the manifest."""
    # 1. sources and flags
    _check_sources(oem_src, singapore_dir, against, from_oem416)
    ids, classes = class_ids(), list(class_ids())
    regions = regions or DEFAULT_REGIONS
    out_dir = Path(out)

    # 2. names only (no raster read yet) -> leak check against what train/val are made of
    names, chosen, against_files = _planned_names(oem_src, singapore_dir, against, regions, classes,
                                                  from_oem416, pool, n_regions, seed)
    _stop_on_leak(against_files, names)
    if not dry_run and out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty: remove it or choose another --out")

    # 3. read, binarize, (write)
    scene_iter = [*(oem_scenes(Path(oem_src), regions, gsd, ids) if oem_src else []),
                  *(singapore_scenes(Path(singapore_dir), classes) if singapore_dir else []),
                  *(oem416_scenes(Path(from_oem416), pool, chosen, ids) if from_oem416 else [])]
    scenes, share, by_source = _read_and_write(scene_iter, out_dir, classes, dry_run)

    # 4. manifest.json, then (optionally) the ClearML Dataset
    manifest = {"created": date.today().isoformat(), "commit": git_state()["commit"], "target_gsd_m": gsd,
                "classes": ids,
                "mask_format": "uint8, 255 = the class, 0 = anything else (OEM id 0 unlabeled included)",
                "against": against or f"{from_oem416} without the chosen regions",
                "regions": regions if oem_src else None,
                **({"oem416": {"pool": pool, "seed": seed, "n_regions": n_regions, "chosen_regions": chosen}}
                   if from_oem416 else {}),
                "counts": by_source, "class_pixel_share": share,
                "scenes": scenes}
    if dry_run:
        print("[test set] --dry-run: nothing written, nothing created in ClearML", flush=True)
        return manifest
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[test set] written to {out_dir}", flush=True)

    if upload:
        manifest["dataset_id"] = _upload(out_dir, name, project)
    else:
        print("[test set] not uploaded: add --upload to create the ClearML Dataset", flush=True)
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--oem-src", help="source A: the OpenEarthMap folder (<region>/images/*.tif, <region>/labels/*.tif)")
    ap.add_argument("--regions", default=",".join(DEFAULT_REGIONS),
                    help="OEM regions to take (default: the 5 prepare_oem skipped)")
    ap.add_argument("--singapore-dir", help="source B: folder with images/, masks/<class>/ and tiles.csv")
    ap.add_argument("--against",
                    help="what train/val are made of: a ClearML Dataset id or a local folder (not with --from-oem416)")
    ap.add_argument("--from-oem416",
                    help="source C: pick whole regions AT RANDOM from a prepared oem_416 folder (no OEM download needed)")
    ap.add_argument("--pool", choices=["val", "train"], default="val",
                    help="--from-oem416: take regions from val (default: no model trained on them) or train")
    ap.add_argument("--n-regions", type=int, default=4, help="--from-oem416: how many whole regions")
    ap.add_argument("--seed", type=int, default=42, help="--from-oem416: the random choice is reproducible with the same seed")
    ap.add_argument("--out", default="data/test_frozen")
    ap.add_argument("--gsd", type=float, default=0.6,
                    help="metres per pixel of source A after resampling (production: 0.55-0.6)")
    ap.add_argument("--name", default="oem-sgp-test-frozen")
    ap.add_argument("--project", default="chisel-segmentation")
    ap.add_argument("--dry-run", action="store_true", help="read and check everything, write and create nothing")
    ap.add_argument("--upload", action="store_true", help="create + finalize the ClearML Dataset (tags frozen, test)")
    a = ap.parse_args()
    if a.dry_run and a.upload:
        raise SystemExit("--dry-run and --upload cannot be combined")
    run(a.oem_src, a.singapore_dir, a.against, a.out, [r for r in a.regions.split(",") if r], a.gsd, a.dry_run,
        a.upload, a.name, a.project, a.from_oem416, a.pool, a.n_regions, a.seed)


if __name__ == "__main__":
    main()
