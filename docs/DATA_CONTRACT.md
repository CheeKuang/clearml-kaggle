# The data contract between `chisel_dataset_prep` and this repository

`chisel_dataset_prep` makes the data; `chisel_training_pipeline` (this repository) trains on it. The only thing that crosses is a **ClearML Dataset per class**
(`chisel-building`, `chisel-road`, `chisel-water`, `chisel-vegetation`). This page is what both sides promise.

```
raw source ─> chisel_dataset_prep: cli.py process ─> quarantine/ ─(you review the EDA report)─> cli.py merge ─> output/<class>/
                                                                                       │
                       cli.py publish  (split by source, checks)  ◄────────────────────┘
                              │  --upload
                              ▼
                 ClearML Dataset  chisel-<class>  ──>  pipeline/pipeline_chisel.yaml  --dataset road=<id> ...
```

## What a dataset holds

```
<dataset>/train/images/<tile>.png    RGB, uint8, 416 x 416, 0.6 m per pixel (lossless PNG)
<dataset>/train/masks/<tile>.png     the SAME file name; 0 = not the class, 255 = the class
<dataset>/val/images/…  val/masks/…  the same, other source images
<dataset>/split.json                 the report: counts, split rule, the checks and their values, the code version
<dataset>/ledger.csv                 one row per tile (source image, tile_status, GSD, country, `split`, …)
<dataset>/skipped_sources.csv        every source photo that gave no tiles, and why
```

Read with `conf/data/chisel_<class>.yaml` (`classes: {<class>: [255]}`). `src/training/train.py` logs `split.json` into every
training run, so a model carries the dataset's split rule, its check results and **the commit of `chisel_dataset_prep` that made it**.

## What `chisel_dataset_prep` promises (and `cli.py publish` checks before it writes anything)

| Promise | Check |
|---|---|
| Every tile is at production scale | `gsd_in_range`: `output_gsd_m` within 0.5 - 0.7 m |
| Tiles and masks are what `TileDataset` reads | `sample_tiles_ok`: 50 tiles opened: 416 x 416 x 3, mask 416 x 416 with only 0 and 255 |
| Train and val share no source image | `no_source_in_both_splits`; the split is `hash(seed, dataset_name, original_image) < val_frac`, so adding sources never moves an existing one |
| Both sides can score the class | `sources_on_both_sides`, `class_in_both_splits` |
| Photos are not lost quietly | `processing_skips_share`: at most 5% of the photos may fail while processing (images without a label are not counted) |
| Tiles without the class are a minority | at most `max_empty_frac` (10%) of the tiles |
| The Singapore test set is never trained on | tiles from Singapore are left out and counted (`left_out.test_only_country`) |

A failed check stops the publish (exit code 2). `--allow <check>` lets one pass; it is written to `split.json` and tagged on the dataset
(`check-override:<check>`). An upload is refused when `chisel_dataset_prep` has uncommitted changes (`--allow-dirty` overrides, and tags `dataset_prep-dirty`).
Dataset tags: `class:`, `gsd:`, `tile:`, `dataset_prep:<commit>`, `source:<set>`.

## What this repository promises

- It reads `train/` and `val/` only and trusts the 0 / 255 masks and the 416 px size; it does not resample.
- A dataset version is never edited. New data is a new version (`--parent latest`: only the difference is stored), and a model is scored
  on the same Singapore test set whatever version it was trained on.

## Versions and the split

Adding a source gives a new dataset version in which every old source is on the side it was on before, so a val score before and after
a data update stays comparable. Changing `split_seed` or `val_frac` is a **new split**, not a new version: scores before and after
cannot be compared.
