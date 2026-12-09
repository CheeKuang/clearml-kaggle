"""Make ONE binary road dataset from OpenEarthMap crops plus DeepGlobe Road Extraction tiles.

  python -m src.data.prepare_deepglobe --deepglobe data/deepglobe/train --out data/road_deepglobe
  python -m src.data.upload --path data/road_deepglobe --name road-deepglobe        # then upload to ClearML
  python -m src.training.train data=road_deepglobe ...                              # conf/data/road_deepglobe.yaml

Why: OpenEarthMap has almost no tropical or South-East Asian scenes. DeepGlobe's imagery is from Thailand, Indonesia and
India (narrow roads, tree edges, unpaved tracks), so it adds the roads the OEM-only model misses in Singapore.

  <deepglobe>/<id>_sat.jpg, <id>_mask.png    DeepGlobe train set: 1024 px at 0.5 m per pixel, mask white = road
  <oem>/{train,val}/{images,masks}/*.png     from src.data.prepare_oem (0.6 m per pixel, 416 px crops, OEM ids)
  -> <out>/{train,val}/images/*.png          oem_<crop>.png  and  deepglobe_<id>_<y>_<x>.png
     <out>/{train,val}/masks/*.png           BINARY: 0 = not road, 255 = road (conf/data/_chisel_base.yaml)
     <out>/split.json                        how it was made, logged by every train Task

What is done to the DeepGlobe tiles: shrink 0.5 m -> 0.6 m per pixel (the scale the Chisel server sees) with INTER_AREA for the
photo and nearest neighbour for the mask, cut the 853 px result into 416 px crops (2 x 2, they overlap by ~20 px), threshold
the mask at 128 (the PNGs are anti-aliased), and drop crops with no road at all beyond --keep-empty (default 0.25) of them,
so the empty crops do not swamp the thin roads. The split is per DeepGlobe tile, so the crops of one tile are never on both
sides. The OEM crops keep the split they already have.

Only DeepGlobe's TRAIN folder has masks (6226 tiles); its valid/test folders do not, so they cannot be used.
Check the licence before a model trained on this goes into production (DeepGlobe is released for research).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .prepare_mix import add_oem
from .prepare_oem import crop_starts, resample


def road_mask(raw: np.ndarray) -> np.ndarray:
    """DeepGlobe mask (grey or RGB, anti-aliased) -> 0 / 255."""
    if raw.ndim == 3:
        raw = raw.max(axis=2)
    return (raw >= 128).astype(np.uint8) * 255


def add_deepglobe(dg: Path, out: Path, val_frac: float, seed: int, src_gsd: float, gsd: float, crop: int,
                  keep_empty: float, limit: int | None) -> dict:
    ids = sorted(p.name[:-len("_sat.jpg")] for p in dg.glob("*_sat.jpg") if (dg / p.name.replace("_sat.jpg", "_mask.png")).exists())
    if limit:
        ids = ids[:limit]
    if not ids:
        raise SystemExit(f"no <id>_sat.jpg with a matching <id>_mask.png found in {dg}")
    rng = np.random.default_rng(seed)
    val_ids = set(rng.choice(ids, int(round(len(ids) * val_frac)), replace=False).tolist())
    factor, share, tiles, dropped = src_gsd / gsd, {"train": [], "val": []}, {"train": 0, "val": 0}, 0
    for tid in ids:
        split = "val" if tid in val_ids else "train"
        image = np.array(Image.open(dg / f"{tid}_sat.jpg").convert("RGB"))
        mask = road_mask(np.array(Image.open(dg / f"{tid}_mask.png")))
        image, mask = resample(image, factor, nearest=False), resample(mask, factor, nearest=True)
        tiles[split] += 1
        for y in crop_starts(image.shape[0], crop):
            for x in crop_starts(image.shape[1], crop):
                m = mask[y:y + crop, x:x + crop]
                if not m.any() and rng.random() >= keep_empty:
                    dropped += 1
                    continue
                name = f"deepglobe_{tid}_{y}_{x}.png"
                Image.fromarray(image[y:y + crop, x:x + crop]).save(out / split / "images" / name)
                Image.fromarray(m).save(out / split / "masks" / name)
                share[split].append(float((m > 0).mean()))
    return {"share": share, "tiles": tiles, "empty_crops_dropped": dropped}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--deepglobe", required=True, help="DeepGlobe road extraction TRAIN folder (<id>_sat.jpg, <id>_mask.png)")
    ap.add_argument("--oem", default="data/oem_416")
    ap.add_argument("--out", default="data/road_deepglobe")
    ap.add_argument("--dg-gsd", type=float, default=0.5, help="metres per pixel of the DeepGlobe tiles")
    ap.add_argument("--gsd", type=float, default=0.6, help="metres per pixel to train at (what the server sends)")
    ap.add_argument("--crop", type=int, default=416)
    ap.add_argument("--val-frac", type=float, default=0.1, help="share of the DeepGlobe tiles that go to val")
    ap.add_argument("--keep-empty", type=float, default=0.25, help="share of crops with no road that are kept")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N tiles (a quick test)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    oem, dg, out = Path(a.oem), Path(a.deepglobe), Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: remove it or choose another --out")
    for split in ("train", "val"):
        for sub in ("images", "masks"):
            (out / split / sub).mkdir(parents=True)

    oem_share = add_oem(oem, out, 4)                       # OEM id 4 = road
    d = add_deepglobe(dg, out, a.val_frac, a.seed, a.dg_gsd, a.gsd, a.crop, a.keep_empty, a.limit)

    summary = {}
    for split in ("train", "val"):
        summary[split] = {"oem_crops": len(oem_share[split]), "deepglobe_crops": len(d["share"][split]),
                          "oem_road_share": round(float(np.mean(oem_share[split] or [0.0])), 4),
                          "deepglobe_road_share": round(float(np.mean(d["share"][split] or [0.0])), 4)}
        print(f"{split}: {summary[split]}")
    (out / "split.json").write_text(json.dumps({
        "class": "road", "method": "OEM crops keep their split; DeepGlobe tiles split at random per tile", "oem": str(oem),
        "deepglobe": str(dg), "seed": a.seed, "val_frac": a.val_frac, "keep_empty": a.keep_empty, "target_gsd_m": a.gsd,
        "deepglobe_gsd_m": a.dg_gsd, "crop_px": a.crop, "deepglobe_tiles": d["tiles"],
        "empty_crops_dropped": d["empty_crops_dropped"], "counts": summary}, indent=2))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
