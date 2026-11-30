# The Singapore test set and the production-change loop

OEM validation cannot tell you whether a model is better on Chisel's imagery: its tiles are a different place, a different
sensor and a different haze. And the val split already picks the checkpoint and the threshold, so its score flatters the
model. The Singapore test set is the measuring stick that is neither of those.

## 1. The idea in one picture

```
 new Chisel crops ──> watch_production.py ──> "does this still look like what we know?"
                                                  │ it changed
                                                  ▼
 Label Studio: you correct pre-labels ──> singapore_export.py ──> test set v2 (v1 + new tiles, v1 untouched)
                                                  ▼
 deployed model, candidate model ──> score_singapore.py ──> IoU per class, old and new tiles reported apart
                                                  ▼
                      better and no worse on the old tiles?  ──> deploy by hand (Docker serve check first)
```

## 2. The commands (all run on your Mac, CPU only)

| Step | Command |
|---|---|
| Label | Label Studio on port 8085 (`data/.ls_venv`), project "Singapore test set": the models' predictions are already drawn, you correct them and press Submit; Skip what is unclear |
| Export | `data/.ls_venv/bin/python tools/singapore_export.py --export export.json --version v1` -> `data/singapore_labelled/v1/` |
| Score | `.venv/bin/python tools/score_singapore.py --models <folder with <class>.onnx + .onnx.json> --test data/singapore_labelled/v1 --out score.json` |
| Watch | `.venv/bin/python tools/watch_production.py --new <folder of new crops> --models <folder> --previous watch_last.json --out watch_now.json` |

`score_singapore.py` runs each whole 2 km crop through the Chisel server's own `slice_and_infer` and
`postprocess_semantic` (imported read-only, nothing in the server is written), with each model's info-file threshold, then cuts
the labelled 640 px tiles out of the stitched result. So it measures what production does: 1280 px slices, black padding at
the edges, stitching. IoU is the summed intersection over the summed union of ALL tiles, only on pixels inside the drawn
circle. `--overlap 0.1` tries the server's `SLICE_OVERLAP_FACTOR` (deployed: 0.0). A class with nothing labelled and nothing
predicted shows `n/a`, not 0.

## 3. Rules

1. **A version is never edited.** `singapore_export.py` refuses a folder that is not empty. New tiles make v2, so a score
   from last month and one from today are still comparable on v1.
2. **Compare models on the same version**, and score the deployed model again on it, not only the candidate.
3. **Read the groups.** The result has `overall`, `version: v1`, `type: forest` ... so "better on new tiles, worse on old
   ones" cannot hide in one average.
4. **Never put tiles of one crop in both train and test.** `src/data/scenes.py` and `make_test_set.py --against` check that.
5. **Small sets give a ranking, not a number.** v1 has 17 tiles from 10 crops, forest-heavy, one cbd and one hdb tile.
6. **Pre-labels bias the score towards the model that made them.** In v1 most tiles were submitted unchanged (tiles identical
   to the pre-label: road 13 of 17, building 15, water 12, vegetation 13), and the pre-labels came from the deployed `flex`
   models, so `flex` scores 1.000 on those tiles against its own output. v1 can show a candidate failing badly (water_aug_ft
   finds 1 % of the open water), but it cannot show a candidate beating `flex`. For v2, draw each tile's pre-label from a
   randomly chosen model among the ones being compared, or label from nothing, so the bias averages out.

## 4. watch_production.py: numbers, no verdicts

It needs no labels. It reports (a) the shift score of the new crops against the production crops we know and against the
training data, with the known-vs-train score as the reference, and the colour numbers that differ most; (b) per class, the
share of the drawn area the model predicts and the share that is uncertain (marked `band` below the info-file threshold but
not `band` above it). Save each run with `--out`; the next run with `--previous` shows every number as a change.

## 5. Production data in the pipeline

`domain_check` compares the training crops with ClearML Dataset **singapore-production** (18 crops, id in
`pipeline/pipeline_oem*.yaml` as `preflight.production.clearml_dataset_id`). Their shift score is 0.60 against the 0.5
limit (optimistic: under 100 images, and `list_images` also counts the duplicate in `_skipped`), so the step is set to
`diagnostic` until there are 100 or more images. A new version of the dataset gets a new id in the YAML.

## 6. Registering base tasks from a clean checkout

ClearML stores the uncommitted changes of the working tree as a diff on every base task. With tracked docs modified, that
diff would travel with every clone. So the four base tasks (`domain-check`, `label-check`, `serve-gate`,
`Unet-resnet34`) were registered from a clean checkout of the pushed commit:

```
git worktree add --force <scratch>/reg refactor/layout    # --force: the branch is checked out in the main folder as well
ln -s <repo>/data <scratch>/reg/data                      # the data is not in git
cd <scratch>/reg && python -m src.gates.domain_check      # and label_check, serve_gate (stop after ~100 s), training.train (same)
rm <scratch>/reg/data && git worktree remove --force <scratch>/reg
```

A detached checkout records the branch as `HEAD`; the real branch name is what the older base tasks have. `label-check` had
never been registered before 2026-11-30, so a pipeline could not have been built.
