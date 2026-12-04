"""Make ONE road dataset from OpenEarthMap crops plus the RURAL tiles of LoveDA.

  python -m src.data.prepare_road_mix --oem data/oem_416 --loveda data/loveda --out data/road_mix
  python -m src.data.upload --path data/road_mix --name road-mix                       # then upload to ClearML
  python -m src.training.train data=road_mix ...                                       # conf/data/road_mix.yaml

Why: OpenEarthMap has few rural scenes, and dirt tracks between fields are the roads the model misses there. LoveDA's
rural tiles are mostly farmland and villages, so adding them gives the road model more of those roads.

  <oem>/{train,val}/{images,masks}/*.png     from src.data.prepare_oem (0.6 m per pixel, 416 px crops, OEM ids; road = 4)
  <loveda>/images/<id>.png, masks/<id>.png   LoveDA tiles, 1024 px at 0.3 m per pixel (road = 3)
  -> <out>/{train,val}/images/*.png          oem_<crop>.png  and  loveda_rural_<id>_<y>_<x>.png
     <out>/{train,val}/masks/*.png           BINARY: 0 = not road, 255 = road (the format of conf/data/_chisel_base.yaml)
     <out>/split.json                        how it was made, logged by every train Task

What is done to the LoveDA tiles: keep the rural ones (--rural-ids), shrink 0.3 m -> 0.6 m per pixel (the scale the
Chisel server sees) with INTER_AREA for the photo and nearest neighbour for the mask, cut the 512 px result into
416 px crops (2 x 2, they overlap by 320 px), keep only road pixels in the mask. The split is per LoveDA tile, so the
crops of one tile are never on both sides. The OEM crops keep the split they already have.

LoveDA is only PUBLISHED as urban + rural, and the local data/loveda folder holds only its validation part (ids 2522 to
4190: rural 2522-3513, urban 3514-4190). Its training part has 1366 more rural tiles: add them to the same folder and
pass their ids with --rural-ids to use them.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from .prepare_oem import crop_starts, resample

OEM_ROAD, LOVEDA_ROAD = 4, 3
LOVEDA_RURAL_VAL_IDS = "2522-3513"          # the rural part of the LoveDA validation set


def parse_ids(spec: str) -> set[int]:
    """"2522-3513,4000-4010" -> {2522, ..., 3513, 4000, ..., 4010}"""
    ids: set[int] = set()
    for part in spec.split(","):
        lo, _, hi = part.strip().partition("-")
        ids.update(range(int(lo), int(hi or lo) + 1))
    return ids


def road_mask(raw: np.ndarray, road_id: int) -> np.ndarray:
    return (raw == road_id).astype(np.uint8) * 255


def link_or_copy(src: Path, dst: Path) -> None:
    """A hard link when both folders are on one disk (no extra space), else a copy."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def add_oem(oem: Path, out: Path) -> dict:
    """Every OEM crop, its mask turned into road / not road."""
    share = {"train": [], "val": []}
    for split in ("train", "val"):
        for image in sorted((oem / split / "images").glob("*.png")):
            raw = np.array(Image.open(oem / split / "masks" / image.name))
            mask = road_mask(raw, OEM_ROAD)
            link_or_copy(image, out / split / "images" / f"oem_{image.name}")
            Image.fromarray(mask).save(out / split / "masks" / f"oem_{image.name}")
            share[split].append(float((mask > 0).mean()))
    return share


def add_loveda_rural(loveda: Path, out: Path, ids: set[int], val_frac: float, seed: int,
                     src_gsd: float, gsd: float, crop: int) -> dict:
    """The rural LoveDA tiles, shrunk to `gsd` and cut into `crop` px squares."""
    names = sorted(int(p.stem) for p in (loveda / "images").glob("*.png") if p.stem.isdigit() and int(p.stem) in ids)
    if not names:
        raise SystemExit(f"no LoveDA tile with an id in --rural-ids found in {loveda / 'images'}")
    rng = np.random.default_rng(seed)
    val_tiles = set(rng.choice(names, int(round(len(names) * val_frac)), replace=False).tolist())
    factor, share, tiles = src_gsd / gsd, {"train": [], "val": []}, {"train": 0, "val": 0}
    for tile in names:
        split = "val" if tile in val_tiles else "train"
        image = np.array(Image.open(loveda / "images" / f"{tile}.png").convert("RGB"))
        mask = road_mask(np.array(Image.open(loveda / "masks" / f"{tile}.png")), LOVEDA_ROAD)
        image, mask = resample(image, factor, nearest=False), resample(mask, factor, nearest=True)
        tiles[split] += 1
        for y in crop_starts(image.shape[0], crop):
            for x in crop_starts(image.shape[1], crop):
                name = f"loveda_rural_{tile}_{y}_{x}.png"
                Image.fromarray(image[y:y + crop, x:x + crop]).save(out / split / "images" / name)
                Image.fromarray(mask[y:y + crop, x:x + crop]).save(out / split / "masks" / name)
                share[split].append(float((mask[y:y + crop, x:x + crop] > 0).mean()))
    return {"share": share, "tiles": tiles}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--oem", default="data/oem_416")
    ap.add_argument("--loveda", default="data/loveda")
    ap.add_argument("--out", default="data/road_mix")
    ap.add_argument("--rural-ids", default=LOVEDA_RURAL_VAL_IDS, help='LoveDA tile ids to use, e.g. "2522-3513,5000-6366"')
    ap.add_argument("--loveda-gsd", type=float, default=0.3, help="metres per pixel of the LoveDA tiles")
    ap.add_argument("--gsd", type=float, default=0.6, help="metres per pixel to train at (what the server sends)")
    ap.add_argument("--crop", type=int, default=416)
    ap.add_argument("--val-frac", type=float, default=0.2, help="share of the LoveDA tiles that go to val")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    oem, loveda, out = Path(a.oem), Path(a.loveda), Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: remove it or choose another --out")
    for split in ("train", "val"):
        for sub in ("images", "masks"):
            (out / split / sub).mkdir(parents=True)

    oem_share = add_oem(oem, out)
    rural = add_loveda_rural(loveda, out, parse_ids(a.rural_ids), a.val_frac, a.seed, a.loveda_gsd, a.gsd, a.crop)

    summary = {}
    for split in ("train", "val"):
        summary[split] = {"oem_crops": len(oem_share[split]), "loveda_rural_crops": len(rural["share"][split]),
                          "oem_road_share": round(float(np.mean(oem_share[split] or [0.0])), 4),
                          "loveda_rural_road_share": round(float(np.mean(rural["share"][split] or [0.0])), 4)}
        print(f"{split}: {summary[split]}")
    (out / "split.json").write_text(json.dumps({
        "method": "OEM crops keep their split; LoveDA rural tiles split at random per tile", "oem": str(oem),
        "loveda": str(loveda), "rural_ids": a.rural_ids, "seed": a.seed, "val_frac": a.val_frac,
        "target_gsd_m": a.gsd, "loveda_gsd_m": a.loveda_gsd, "crop_px": a.crop, "loveda_tiles": rural["tiles"],
        "counts": summary}, indent=2))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
