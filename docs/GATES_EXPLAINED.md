# The gates explained: what `src/gates/` checks, with worked examples

A "gate" is a check that runs as a step of the pipeline and can stop it. There are two kinds: the **data gate**
(is the data fit to train on?) and the **serving gate** (will the models fit on the Chisel server?). This guide explains
the code in `src/gates/` with small examples. Every number in the examples was produced by running the real code.

## 1. The folder at a glance

| File | What it is | Used by |
|---|---|---|
| `preflight.py` | the checks of two splits (train vs val): domain shift, rarity, label balance | `label_check.py`, `production_shift.py` (reuses its shift test), and `train.py` when `preflight.enabled` |
| `production_shift.py` | does PRODUCTION look like the training data? A command you run on your machine, `--prod-dir` on the pipeline launcher, and the code of the `domain_check` step | you, `src/orchestration/pipeline.py`, `domain_check.py` |
| `domain_check.py` | the pipeline step `domain_check`: train split vs **production** images (section 2.4) | the pipeline |
| `label_check.py` | the pipeline step `label_check`: rarity and label balance, train vs val (domain shift switched off) | the pipeline |
| `serve_check.py` | the serving measurement: loads the ONNX models and times them like the server does | `serve_gate.py`, and `docker/serve_check.sh` (section 3.3) |
| `serve_gate.py` | the serving gate as a ClearML Task, the pipeline steps `serve_gate_pre` and `serve_gate_post` | the pipeline |

The pattern is the same for all of them: a plain **checking** file (`preflight.py`, `production_shift.py`,
`serve_check.py`) that knows nothing about the pipeline, and a thin **wrapper** (`domain_check.py`, `label_check.py`,
`serve_gate.py`) that makes it a pipeline step.

**How a gate stops a pipeline.** Each check has a `mode` in its config:
- `gate`: a violation marks the step failed and exits with code 2 (`fail_gate` in `src/common/clearml_utils.py`). The steps after it are never created.
- `diagnostic`: the scores are reported in ClearML but nothing is stopped.

**The whole flow.**

```
 BEFORE TRAINING: three gates, side by side
   domain_check    train vs PRODUCTION images (val = baseline only)   blocks above 0.5
   label_check     train vs VAL: rarity + label balance               reports only (diagnostic)
   serve_gate_pre  untrained models fit the server?                   rough: Kaggle enforces no limits
        |  all three pass
        v
 TRAINING: train_<class>, one model per class
        |  all done
        v
 AFTER TRAINING
   serve_gate_post the real ONNX models fit?                          rough: Kaggle enforces no limits
        |
        v
 ON YOUR MAC, BEFORE DEPLOY
   docker/serve_check.sh   the same ONNX files, 4 CPU / 16 GiB enforced  the REAL verdict (section 3.3)
        |  passed
        v
   deploy to the Chisel server
```

| Stage | Step | Compares | If it fails |
|---|---|---|---|
| before training | `domain_check` | train vs production | exit 2: no training starts |
| before training | `label_check` | train vs val | nothing: it only reports |
| before training | `serve_gate_pre` | untrained models vs the limits | exit 2: no training starts |
| after training | `serve_gate_post` | trained models vs the limits | the step fails, and it shows in ClearML |
| before deploy | Docker serve check | trained models vs the **enforced** limits | you don't deploy |

Why both `serve_gate_*` and Docker? They run the same measuring code. The pipeline steps run on Kaggle, which cannot
start containers, so they are an early warning that stops a model that is far too big before you spend GPU time on it.
Docker gives the real verdict, with enforced limits and the server's library versions.

**Not a pipeline step: leakage.** There is no leakage gate in the pipeline. The check that no scene of the frozen test set
is also in train/val is done once, when you build the test set: `python -m src.data.make_test_set --against <train/val id>`
refuses (exit code 2) when a scene is shared (`src/data/scenes.py`).

## 2. The data checks: `preflight.py`

It compares two parts of your dataset, the **reference** (train) and the **candidate** (val), on a random sample of up
to 500 tiles each (`conf/preflight/default.yaml`). It has three checks.

| Check | Question | Mode in `conf/preflight/default.yaml` | Limit |
|---|---|---|---|
| **Domain shift** | do val images look like train images? | `gate` | `max_shift` 0.5 |
| **Label balance** | does each class take up a similar share of the tiles in both? | `diagnostic` | `max_wasserstein` 0.05, `max_ratio_gap` 0.5 |
| **Rarity** | is any class too rare, in either split? | `diagnostic` | `min_tile_frac` 0.10, `min_mean_ratio` 0.01 |

The flow in the code: `gate_preflight` samples the tiles, then `run_preflight` runs `knn_interleaving` (domain shift),
`class_rarity` and `label_balance` (both per class), writes `preflight.json`, and fails the Task if a check in `gate` mode is violated.

**Who runs which check.**

| Where | Domain shift | Rarity, label balance |
|---|---|---|
| pipeline step `label_check` | switched off (`label_check.py` sets `domain_shift.enabled = False`) | yes |
| pipeline step `domain_check` | not `preflight.py`: train vs **production**, see section 2.4 | no |
| `train.py` with `preflight.enabled=true` (a run on its own) | yes, train vs val | yes |
| the pipeline's `train_<class>` steps | no: the pipeline sets `preflight.enabled: false` | no |

**Note.** Rarity and label balance are both `diagnostic` by default, so with the default config `label_check` reports
but can never stop the pipeline. To make it a real gate, pass `--param preflight.label_balance.mode=gate` to the
launcher (that key is tunable in `conf/config.yaml`). `preflight.rarity.mode` is not in that list yet, so for rarity
change `conf/preflight/default.yaml`.

### 2.1 Domain shift: `knn_interleaving`

**The idea.** Describe every image by a few numbers. For each image, find its nearest neighbours, its "friends". If
train and val look alike, a train image's friends should include plenty of val images. If val looks different, a train
image's friends are all train images.

**The numbers describing an image** (`stats_features`): for each colour channel, the mean, the standard deviation, and
the 5th and 95th percentile. For an RGB image that is 3 x 4 = 12 numbers.

**A small example.** To keep it readable, each image is described by one number, its brightness. There are 8 images:
numbers 0 to 3 are train and numbers 4 to 7 are val, and we use `k = 2` friends each.

*Case A: well mixed.* Train brightness `[10, 20, 30, 40]`, val brightness `[15, 25, 35, 45]`.

```
image number:   0   1   2   3 | 4   5   6   7
pile (split):   0   0   0   0 | 1   1   1   1      0 = train, 1 = val
brightness:    10  20  30  40 | 15  25  35  45
```

**Step 1, `neighbours`.** One row per image: the **image numbers** of its 2 nearest friends (the image itself is removed).
```
image 0 (brightness 10): [4 1]   friends are image 4 (15) and image 1 (20)
image 1 (brightness 20): [5 4]   friends are image 5 (25) and image 4 (15)
image 2 (brightness 30): [5 6]
image 3 (brightness 40): [7 6]
image 4 (brightness 15): [0 1]
image 5 (brightness 25): [2 1]
image 6 (brightness 35): [2 3]
image 7 (brightness 45): [3 6]
```

**Step 2, `split[neighbours]`.** `split` is a lookup table: `split[4]` means "which pile is image number 4 in?". Each
friend's image number is swapped for its pile.
```
image 0: friends [4 1] -> [split[4] split[1]] = [1 0]     friend 4 is val (1), friend 1 is train (0)
image 1: friends [5 4] -> [1 1]                            both friends are val
...
```

**Step 3, `other`.** For each image, the share of friends that are from the *other* pile than its own.
```
image 0 is train (0), its friends' piles are [1 0]  -> 1 of 2 differ = 0.5
image 1 is train (0), its friends' piles are [1 1]  -> 2 of 2 differ = 1.0
other = [0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5]        average 0.875
```

**Step 4, `expected`.** What `other` would be if the piles were mixed at random. For any image, 4 of the other 7 images
are from the other pile: `4/7 = 0.571`.

**Step 5, the score.**
```
shift_score = clip( 1 - mean(other) / mean(expected), 0, 1 )
            = clip( 1 - 0.875 / 0.571, 0, 1 )  =  0
```
The strangers show up more often than by chance, so the piles are fully mixed and the score is 0.

*Case B: partly separated.* Train `[10, 20, 30, 40]`, val `[32, 42, 52, 62]`: val is brighter and overlaps only at the top.
```
image 0 (10): friends [1 2] -> piles [0 0]   both train      other = 0.0
image 2 (30): friends [4 1] -> piles [1 0]   one of each     other = 0.5   <- sits where the piles overlap
image 3 (40): friends [5 4] -> piles [1 1]   both val        other = 1.0   <- its nearest friends are val
image 7 (62): friends [6 5] -> piles [1 1]   both val        other = 0.0   <- own pile
other = [0, 0, 0.5, 1, 1, 0.5, 0, 0]       average 0.375

shift_score = 1 - 0.375 / 0.571 = 0.344
```
Friends come from the other pile only 0.375 of the time, below the 0.571 of a random mix, so the piles partly separate.

**How to read the score.**

| Score | Meaning |
|---|---|
| 0 | train and val are mixed as much as chance, or more |
| about 0.3 | partly separated: val looks somewhat different |
| close to 1 | fully separated: val looks different from train |
| above `max_shift` (0.5) | the gate fails and the pipeline stops |

The result also has `shift_score_ref` (looking only from the train images) and `shift_score_cand` (from the val images).

*A real result.* On OpenEarthMap, with val being 11 whole cities that training never saw, the gate gave **0.35** (train
side 0.27, val side 0.43). That is about like case B: val looks somewhat different, as it should for different cities,
and it passes the 0.5 limit.

*Case C: fully separated.* Train `[10, 20, 30, 40]`, val `[110, 120, 130, 140]`. Every friend is from its own pile:
`other` = 0 everywhere, so `shift_score = 1 - 0 / 0.571 = 1`.

**All five cases, with two edge cases (D, E)**, run through the real `knn_interleaving` with `k = 2`:

| Case | Input | other | expected | shift | train side | val side |
|---|---|---|---|---|---|---|
| A mixed | as above | 0.875 | 0.571 | **0.000** | 0.000 | 0.000 |
| B partly separated | as above | 0.375 | 0.571 | **0.344** | 0.344 | 0.344 |
| C fully separated | as above | 0.000 | 0.571 | **1.000** | 1.000 | 1.000 |
| D unequal sizes | train `[10, 20, 30, 40]`, val `[110, 120]` (far apart) | 0.167 | 0.533 | **0.688** | 1.000 | 0.375 |
| E exact ties | train `[5, 5, 5, 5]`, val `[5, 5, 5, 5]` (all identical) | 0.500 | 0.571 | **0.125** | 1.000 | 0.000 |

*Case D.* The two sets are fully separated, but the score is only 0.688. A val image has only one other val image, so
with `k = 2` one of its friends **must** come from train: the val side can never reach 1. In general, the score
understates the separation when one side has about `k` items or fewer. With `k = 10` and 300 per side this does not
matter. It does matter if a production folder gives only a few dozen windows.

*Case E.* The images are identical, so the honest answer is 0. The code removes the first friend of each image because
it assumes that friend is the image itself. With exact ties the neighbour search may list another identical image first,
and the sides come out lopsided. Real colour statistics practically never tie. One exception: completely black (no-data)
training tiles are identical to each other.

### 2.2 Label balance: `label_balance`

**The idea.** For one class (say road), measure how much of each tile it covers: its share of the tile's pixels. Then
compare the list of shares in train with the list in val. If val has far less road, a model could look good or bad for the
wrong reason.

It reports, per class:

| Value | Meaning |
|---|---|
| `wasserstein` | how different the two lists of shares are (a distance: 0 means the same distribution) |
| `mean_ratio_ref`, `mean_ratio_cand` | the average share in train and in val |
| `ratio_gap_rel` | the relative gap between those two averages: `abs(a - b) / max(a, b)` |
| `empty_tile_frac_ref`, `_cand` | the share of tiles with none of this class |

**Example 1: similar.** Road share per tile, six tiles each:
```
train: [0.00, 0.04, 0.06, 0.08, 0.10, 0.12]    average 0.067
val:   [0.00, 0.05, 0.06, 0.07, 0.10, 0.13]    average 0.068
wasserstein 0.005  (limit 0.05)    ratio_gap_rel 0.024  (limit 0.5)    -> PASS
```

**Example 2: val has far less road.**
```
train: [0.00, 0.04, 0.06, 0.08, 0.10, 0.12]    average 0.067,  1 of 6 tiles empty
val:   [0.00, 0.00, 0.01, 0.02, 0.02, 0.03]    average 0.013,  2 of 6 tiles empty
wasserstein 0.053  (over 0.05)    ratio_gap_rel 0.80  (over 0.5)    -> both limits violated
```
In `diagnostic` mode (the current setting) this is reported in ClearML but does not stop the pipeline.

**Edge cases** (real `label_balance`):

| Case | train | val | wasserstein | ratio_gap_rel | Result |
|---|---|---|---|---|---|
| 1 similar | example 1 | example 1 | 0.0050 | 0.024 | pass |
| 2 less road | example 2 | example 2 | 0.0533 | 0.800 | both limits violated |
| 3 gap exactly on the limit | `0.02` in every tile | `0.01` in every tile | 0.0100 | **0.500** | pass: the test is `>`, so 0.5 itself passes |
| 4 class absent in both | all `0` | all `0` | 0.0000 | 0.000 | pass: nothing to compare (rarity catches this) |

Case 3 shows a weakness of the relative gap for a rare class. A difference of one percentage point (2% vs 1%) is already
on the limit, while 40% vs 30% gives only 0.25. The Wasserstein distance (0.01 against 0.05) measures the gap in
absolute terms, which is why both are reported.

*A real result.* On OpenEarthMap, the gate flagged only vegetation: wasserstein 0.070 against 0.05, because the held-out
cities are greener. Building (0.049), road (0.011) and water (0.020) were under the limit.

### 2.3 Rarity: `class_rarity`

**The idea.** Label balance compares train with val. It cannot tell you that a class is rare in *both*. If water is in
only 10% of the tiles, a model sees few examples and a validation score rests on a handful of tiles, so it swings from
epoch to epoch. The rarity check looks at each class in each split on its own.

For every class and every split it reports:

| Value | Meaning |
|---|---|
| `tiles_with` | how many of the sampled tiles contain at least one pixel of the class |
| `tile_frac` | that count as a share of the sampled tiles. Flagged below `min_tile_frac` (0.10) |
| `mean_ratio` | the class's average share of a tile's pixels. Flagged below `min_mean_ratio` (0.01) |

**Example.** Water in 200 sampled val tiles:
```
train: 200 of 200 tiles contain water (100%), average 24% of a tile      -> fine
val:     6 of 200 tiles contain water (3%),   average 0.9% of a tile     -> flagged: 3% is below 10%, and 0.9% is below 1%
```
It is `diagnostic`: the report names the class and the split, and nothing is stopped. Set `mode: gate` in
`conf/preflight/default.yaml` to stop the pipeline instead.

**Edge cases** (real `class_rarity`, 200 tiles):

| Case | tile_frac | mean_ratio | Result |
|---|---|---|---|
| train water above | 1.00 | 0.240 | pass |
| val water above | 0.03 | 0.009 | flagged twice |
| exactly on both limits: 20 tiles at 10% coverage, 180 empty | **0.10** | **0.010** | pass: the tests are `<`, so the limit itself passes |
| one pixel of the class in every 416 px tile | 1.00 | 0.000006 | flagged by `mean_ratio` only |

*A real result.* OpenEarthMap, 500 sampled tiles per split. No class is flagged:

| Class | Train: tiles with the class, average share | Val: tiles with the class, average share |
|---|---|---|
| building | 94%, 19.7% | 91%, 14.8% |
| road | 94%, 7.2% | 86%, 6.2% |
| water | 49%, 3.4% | 45%, 5.1% |
| vegetation | 99%, 26.5% | 99%, 33.5% |

Water is the rarest, and still in about half of the tiles. A tile counts if it has one pixel of the class, so a high
`tile_frac` with a tiny `mean_ratio` can happen: that is why both numbers are checked.

### 2.4 Production shift: `production_shift.py`

**The question.** The checks above compare train with val, so they can only say that the dataset is consistent with
itself. This check asks the question that matters for Chisel: *do the images the server will see look like the images
the model learns from?* It needs no labels, and when you run it yourself nothing is uploaded.

> **In layman's terms:** describe every photo with 12 numbers about its colours. Put the training photos and the
> production photos in one room. If each photo's nearest neighbours often come from the *other* group, the two groups
> look alike. If they only come from their *own* group, they look different, and the report says in which numbers.

**The whole picture.**

```
production images --(1) cut 416 px windows--+
                     opaque, not black       |
training split -----(1) 300 random tiles ----+--(2) 12 colour numbers per image
val split ----------(1) 300 random tiles ----+        |
(val = the baseline)                                  +--(3) neighbour test -> score -> verdict
                                                      +--(4) which numbers differ
```

The baseline goes through the same steps: train against val shows what "alike" looks like for this dataset.

**Run it** (on your own machine):

```
python -m src.gates.production_shift --prod-dir <folder of production images> --root data/oem_416
```

Options: `--feature stats|encoder|both` (colour numbers, or the model's encoder features), `--n` tiles per side (300),
`--per-image` windows from one image (8), `--tile` window size (416, the same as the training crops), `--out result.json`.

**Step 1: the images** (`production_set`, `split_set`). Each production image is cut into 416 px windows. A window is
used only if every pixel is opaque (inside the drawn polygon) and it is not black (mean above 20 of 255). At most 8
windows come from one image, then all windows together are cut down to 300. On the other side: 300 random tiles of the
training split, and 300 of the val split for the baseline.

**Step 2: 12 colour numbers per image** (`stats_features`). For each of R, G and B: the **mean** (how bright), the
**standard deviation** or std (how much contrast), and the **5th and 95th percentile**, p5 and p95 (how dark the darks
and how bright the brights are: 5% of the pixels are below p5). Why not the mean alone? Two images with the same mean
can look very different. One channel, four pixels each (run through the code):

| | pixels | mean | std | p5 | p95 |
|---|---|---|---|---|---|
| contrasty | 0.2, 0.4, 0.6, 0.8 | 0.500 | 0.224 | 0.230 | 0.770 |
| hazy | 0.4, 0.45, 0.55, 0.6 | 0.500 | 0.079 | 0.408 | 0.593 |

The mean can't tell them apart. The other three can: haze lifts the darks (p5 up), dims the brights (p95 down) and
flattens the contrast (std down).

**Step 3: the score and the verdict** (`knn_interleaving`, section 2.1). First each of the 12 columns is standardised
(minus its average, divided by its spread, over both sets together), so that a std, which has a small range, counts as
much as a mean, which has a large one. Then comes the neighbour test of section 2.1: 0 = mixed as much as chance,
1 = fully separated. The verdict compares only the production score with the limit (0.5, `max_shift`, or
`--warn-above`). The test is "above", so a score exactly on the limit passes:

| Production score | Verdict |
|---|---|
| 0.22 (like the baseline) | looks like the training data: pass |
| 0.50 (exactly on the limit) | looks like the training data: pass |
| 0.60 (your Singapore crops, below) | looks different: fails in `gate` mode |

**Step 4: which numbers differ** (`feature_gaps`, `stats` only). For each of the 12 numbers, the **gap** is
`(average of production - average of train) / spread`, with the spread measured over both sets together (the same
scale as step 3). Positive means production is higher. The same gap is worked out for val, the baseline column, which
shows what a normal gap looks like. A hand check for `std_B`, two images each:

```
train:       0.15, 0.17   average 0.16
production:  0.04, 0.06   average 0.05
spread over all four: 0.0559
gap = (0.05 - 0.16) / 0.0559 = -1.97      (the code gives -1.968)
```

Rough scale: about 0.1 is normal variation, about 1 is a clear difference. Two equal groups that are completely apart
top out around 2 (2.12 in `tests/test_production_shift.py`).

**A worked example: six tiny images, all four steps.** To see the whole check by hand, take 6 grey images of 4 pixels
each (grey means R = G = B, so each number appears three times in the 12). Three are training images with strong
contrast, T1 to T3. Two are hazy production images, P1 and P2. P3 is a production image that happens to look like
training. We use `k = 2` neighbours. The real check uses 12 different numbers, `k = 10`, and 300 tiles against up to 300
windows, but the steps are the same.

| Image | Pixels | Group |
|---|---|---|
| T1 | 0.10, 0.40, 0.60, 0.90 | train, sharp |
| T2 | 0.05, 0.35, 0.65, 0.95 | train, sharp |
| T3 | 0.15, 0.45, 0.55, 0.85 | train, sharp |
| P1 | 0.40, 0.45, 0.55, 0.60 | production, hazy |
| P2 | 0.42, 0.47, 0.53, 0.58 | production, hazy |
| P3 | 0.20, 0.40, 0.60, 0.80 | production, but sharp |

*Describe each image* (`stats_features`; the R channel is shown, G and B are identical):

| | mean | std | p5 | p95 |
|---|---|---|---|---|
| T1 | 0.500 | 0.292 | 0.145 | 0.855 |
| T2 | 0.500 | 0.335 | 0.095 | 0.905 |
| T3 | 0.500 | 0.250 | 0.195 | 0.805 |
| P1 | 0.500 | 0.079 | 0.407 | 0.593 |
| P2 | 0.500 | 0.060 | 0.427 | 0.572 |
| P3 | 0.500 | 0.224 | 0.230 | 0.770 |

*Standardise:* each column minus its average, divided by its spread, over all 6 images. This is the position of each
image that the distances below are measured between.

| | mean | std | p5 | p95 |
|---|---|---|---|---|
| T1 | 0.00 | +0.82 | -0.84 | +0.84 |
| T2 | 0.00 | +1.25 | -1.23 | +1.23 |
| T3 | 0.00 | +0.42 | -0.44 | +0.44 |
| P1 | 0.00 | -1.24 | +1.25 | -1.25 |
| P2 | 0.00 | -1.42 | +1.41 | -1.41 |
| P3 | 0.00 | +0.16 | -0.16 | +0.16 |

The mean is 0.500 for all of them, so after standardising it is 0 everywhere and tells the check nothing here. The std,
p5 and p95 put the hazy images (P1, P2) on one side and the sharp ones on the other.

*How one standardised number is made.* Take T3's std. The std column of the 6 images has an average of 0.2067 and a
spread (standard deviation) of 0.1030, so T3's 0.250 becomes `(0.250 - 0.2067) / 0.1030 = +0.42`. Every number of every
image is turned into "how many spreads above or below the average" the same way. The mean column is 0.500 for all 6, so it
has no spread and becomes 0 everywhere.

*How one distance is made.* The distance between two images is the straight-line distance between their 12
standardised numbers: subtract them number by number, square each difference, add the squares, take the square root.
For **T3 and P3** (exact values from the code):

```
number:        mean (R, G, B)   std (R, G, B)       p5 (R, G, B)          p95 (R, G, B)
T3 - P3:       0, 0, 0          0.256 x 3           -0.278 x 3            0.278 x 3
squared:       0, 0, 0          0.0657 x 3          0.0775 x 3            0.0775 x 3
sum of the 12 squares = 3 x (0.0657 + 0.0775 + 0.0775) = 0.6623
distance = square root of 0.6623 = 0.81
```

Each difference appears 3 times because the images are grey, so R, G and B are the same. In a colour image the three
channels would differ.

*One distance for all 12 numbers, not one per number.* The check never asks "is T3 closer to P3 in contrast?" or
"in brightness?" separately. It adds all 12 squared differences into one sum, so each pair of images gets **one**
distance. That is the Euclidean (straight-line) distance: `knn_interleaving` calls `NearestNeighbors(n_neighbors=k + 1)`
(`preflight.py:47`) without choosing a metric, and scikit-learn's default is Minkowski with p = 2, which is Euclidean
*(checked in this repo's .venv: `default metric: minkowski p = 2`)*.

```
T3 vs P3:   12 differences --square--> 12 squares --add--> 0.6623 --square root--> 0.81   (one distance)
```

> **In layman's terms:** like the distance between two towns on a map. You don't judge "how far north" and "how far
> east" one at a time; you combine them into one straight line. Here the map has 12 directions instead of 2.

Because all 12 are added together, a number with a big range would drown out the others. That is why the columns are
standardised first (`preflight.py:44`): after it, one spread of difference in contrast counts exactly as much as one
spread in brightness. A big difference in a single number is still enough to make two images far apart; the numbers
that do not differ add nothing, but they do not cancel it.

The per-number view exists too, but only to explain the result, not to decide it:

| | All 12 combined into one distance | One number at a time |
|---|---|---|
| Used for | the neighbours, so the shift score and the pass/fail | the "what differs" table (step 4) |
| Code | `knn_interleaving`, `preflight.py` | `feature_gaps`, `production_shift.py` |
| Answers | do the two groups look different? | in which numbers? |

*All the distances.* For each row, the two smallest numbers (in bold) are that image's 2 nearest neighbours:

| | T1 | T2 | T3 | P1 | P2 | P3 |
|---|---|---|---|---|---|---|
| T1 | - | **1.22** | **1.20** | 6.24 | 6.74 | 2.01 |
| T2 | **1.22** | - | **2.42** | 7.46 | 7.96 | 3.23 |
| T3 | **1.20** | 2.42 | - | 5.04 | 5.54 | **0.81** |
| P1 | 6.24 | 7.46 | 5.04 | - | **0.50** | **4.23** |
| P2 | 6.74 | 7.96 | 5.54 | **0.50** | - | **4.73** |
| P3 | **2.01** | 3.23 | **0.81** | 4.23 | 4.73 | - |

How to read it: T3's row has 0.81 (P3) and 1.20 (T1) as its two smallest, so its neighbours are P3 and T1. P1's two
smallest are 0.50 (P2) and 4.23 (P3), so both its neighbours are production images even though P3 is far away: with
`k = 2` it must take two, and every training image is further still (5.04 and more). The table is symmetric
(T3 to P3 = P3 to T3), but each image picks from its own row.

*Count the neighbours from the other group:*

| Image | Its 2 nearest | From the other group |
|---|---|---|
| T1 | T3, T2 | 0 of 2 = 0.0 |
| T2 | T1, T3 | 0 of 2 = 0.0 |
| T3 | **P3**, T1 | 1 of 2 = 0.5 |
| P1 | P2, P3 | 0 of 2 = 0.0 |
| P2 | P1, P3 | 0 of 2 = 0.0 |
| P3 | **T3, T1** | 2 of 2 = 1.0 |

*The score.* The average "from the other group" is (0 + 0 + 0.5 + 0 + 0 + 1) / 6 = **0.25**. By pure chance it would be
3 of the 5 other images = **0.60**. So `shift_score = 1 - 0.25 / 0.60 = 0.583`. The hazy images only have production
neighbours; P3 and T3 find each other because they look alike. Run it yourself:

```python
import numpy as np
from src.gates.production_shift import ImageSet
from src.gates.preflight import stats_features, knn_interleaving

# the six images of the table above: T = train (sharp), P = production (P1, P2 hazy; P3 sharp)
pixels = {"T1": [0.10, 0.40, 0.60, 0.90], "T2": [0.05, 0.35, 0.65, 0.95], "T3": [0.15, 0.45, 0.55, 0.85],
          "P1": [0.40, 0.45, 0.55, 0.60], "P2": [0.42, 0.47, 0.53, 0.58], "P3": [0.20, 0.40, 0.60, 0.80]}

# a grey 2 x 2 image per name, as (3 channels, 2, 2) like the check expects
as_set = lambda names: ImageSet([np.tile(np.array(pixels[n], np.float32).reshape(1, 2, 2), (3, 1, 1)) for n in names])
f_train, f_prod = stats_features(as_set(["T1", "T2", "T3"])), stats_features(as_set(["P1", "P2", "P3"]))
r = knn_interleaving(f_train, f_prod, k=2)
print(round(r["shift_score"], 3), round(r["shift_score_ref"], 3), round(r["shift_score_cand"], 3))
```

Output *(run here, `PYTHONPATH=. python`)*:

```
0.583 0.722 0.444
```

How to read it: 0.583 is the whole-check score (it matches the hand calculation). 0.722 is the score looking from the
training images only, and 0.444 looking from the production images only: P3 pulls the production side down.

If P3 were hazy too, every image would have only its own group as neighbours, the average "other" would be 0, and the
score would be 1.

**Why these four numbers, and why all of them.** I could not find a note from whoever chose them, so this is what the
tests below show, run with the real functions. Each number answers one plain question about how an image looks:
**mean** (how bright), **std** (how much contrast), **p5** (how dark the darks are), **p95** (how bright the brights
are). Another reason is that the "what differs" table of the report reads out in these words ("less contrast", "lighter
darks", "duller brights"), so a person can act on it.

*Test 1: three kinds of difference, one at a time.* Two groups of 20 images (100 pixels each, `k = 5`). Group A is
ordinary. Group B differs in exactly one way. In every group the mean and the std vary by the same amount from image to
image, so only the named difference is there. The cells are the shift score (0 = not noticed, 1 = fully noticed):

| Group B differs from A by | mean only | std only | p5 + p95 | mean + std | all four |
|---|---|---|---|---|---|
| **darker** (every pixel -0.2) | **1.00** | 0.06 | **1.00** | **1.00** | 1.00 |
| **hazy** (contrast x 0.4) | 0.00 | **1.00** | **1.00** | **1.00** | 1.00 |
| **other tone shape** (same mean and std: mostly mid-grey with dark and bright spots, against evenly spread tones) | 0.01 | 0.00 | **1.00** | 0.01 | 0.99 |

How to read it: no pair of numbers is enough for every difference, and the four together caught all three.
- The mean alone misses haze (0.00), and the std alone misses a plain darkening (0.06).
- Mean and std together miss a change in shape (0.01): the second kind of image is mostly mid-grey with a few deep
  shadows and bright highlights. Something like that could happen on a plain scene with building shadows and bright
  roofs, though this test is synthetic and does not show that Singapore looks like this.
- p5 and p95, the ends of the tone range, **catch all three here by themselves**, because both a shift and a squeeze
  move them. So for these three cases the mean and std are not strictly needed. They are kept because they measure
  brightness and contrast directly, which is what lets the report say "less contrast" in plain words. Whether p5 + p95
  alone would do as well on real data I did not test (test 3 below tried single numbers and std + p5).

*Test 2: why the 5th and 95th percentile, and not the darkest and brightest pixel.* One hot pixel (value 1.0) in an
ordinary image with tones between 0.2 and 0.8:

| Number | Before | After one hot pixel | Moves |
|---|---|---|---|
| brightest pixel (max) | 0.797 | 1.000 | **0.203** |
| p95 | 0.772 | 0.772 | 0.000 |
| darkest pixel (min) | 0.207 | 0.207 | 0.000 |
| p5 | 0.230 | 0.230 | 0.000 |

One stray pixel (a glint, a dead sensor pixel) changes the max a lot and the p95 not at all, because it is only 1% of
the pixels and the percentile looks at 5%.

*Test 3: your real data, with different numbers left in.* Train against Singapore production, and against the val split
as the baseline, each over three different random samples (seeds 0 to 2). The range over the three seeds is shown:

| Numbers used | Baseline (train vs val) | Production |
|---|---|---|
| mean | 0.14 to 0.20 | 0.52 to 0.53 |
| std | 0.08 to 0.11 | 0.49 to 0.55 |
| p5 | 0.18 to 0.25 | 0.68 to 0.70 |
| p95 | 0.18 to 0.20 | 0.32 to 0.34 |
| std + p5 | 0.20 to 0.21 | 0.66 to 0.69 |
| **all four (what the check uses)** | **0.22 to 0.28** | **0.60 to 0.65** |

What this says, plainly:
- On Singapore, **every choice says "different"** (production well above the baseline), so the verdict does not depend
  on which numbers are used.
- p5 alone shows the biggest gap (0.68 to 0.70 against 0.18 to 0.25), and p95 alone the weakest (0.32 to 0.34). Using
  all four gives a somewhat smaller gap (0.60 to 0.65 against 0.22 to 0.28) than std + p5. So **all four are not the
  sharpest choice for this one case.**
- The case for all four is that the check is not tuned to haze. Tests 1 and 2 show that darker, hazy and
  differently-shaped images are caught by different numbers, and production could differ in any of those ways next
  time. Four plain numbers per channel cover all of them, at the small cost in sharpness shown above.
- I did not test adding more numbers. Each one is one more direction in the distance, so a number that does not differ
  dilutes the ones that do, which is the small loss you see between "p5 alone" and "all four".

Changing the numbers is a small edit to `stats_features` in `preflight.py` (and to `STAT_NAMES` in
`production_shift.py`, which names them in the report). It changes every score, so the 0.5 limit would need to be
judged again.

**A real run on your Singapore crops** (2026-11-26, `data/singapore_raw`, the command above with `--feature stats`).
This is the exact printout, in two parts. Long lines wrap on the page; on screen each is one line.

*Part 1: the images and the score.*

```
reference : 300 tiles of data/oem_416/train
production: 152 windows of 416 px from 19 images (0 skipped: no fully opaque window)
WARNING   : only 19 independent images. Windows from one image look alike, so the production score is optimistic; use 100 or more images for a firm number.

features: stats
                          shift   reference side   other side
  train vs val (baseline)   0.22             0.09         0.34
  train vs production      0.60             0.51         0.70
  -> production looks different from the training data (score above 0.5)
```

How to read it: 0.60 for production against 0.22 for the baseline. Singapore is clearly further from training than the
held-out OpenEarthMap cities are, and it is above the 0.5 limit. The WARNING says 19 images is few, so treat 0.60 as a
rough figure, not a firm one.

*Part 2: what differs.*

```
  what differs: each image is 12 colour numbers (mean, std, p5, p95 of R, G, B). Average gap from the train split,
  in standard deviations of that number (+ = higher than train). The baseline column is what a normal gap looks like here.
    number    val (baseline)      production   reads as (production)
    std_B              -0.13           -1.13   less contrast in B
    std_G              +0.05           -1.04   less contrast in G
    p5_B               +0.11           +1.03   lighter darks in B
    p95_G              -0.11           -0.85   duller brights in G
    p95_R              +0.08           -0.78   duller brights in R

0 = mixed as much as chance, 1 = fully separated. Read the production score against the baseline, not on its own.
```

How to read it: the baseline column stays within about 0.1 of zero, while production reaches about 1. Production has
much less contrast (std down), lighter darks (p5 up) and duller brights (p95 down). That is **haze**, the same thing
you saw in the Google imagery, measured without any labels.

**What to do with it:** add hazy, low-contrast images to training, or turn on the photometric augmentation
(`augment.photometric.enabled`, `src/data/production_look.py`). Then run the check again and see if the gaps shrink.

The score says the images *look* different, not how accurate the model will be on them. For accuracy you need
labelled production crops.

**What a high score does and does not mean.** Does the check tell you that production is from a different country? Only
partly. Pairs of OpenEarthMap training cities, 120 tiles each, through the real code (`k = 10`, run on 2026-11-26):

| City A | City B | What | Colour (`stats`) | Encoder |
|---|---|---|---|---|
| aachen | aachen (other half) | same city, split in two | **0.03** | **0.02** |
| koeln | duesseldorf | Germany vs Germany, 35 km apart | 0.39 | 0.44 |
| lima | ica | Peru vs Peru, both dry coast | 0.66 | 0.61 |
| tokyo | kyoto | Japan vs Japan | 0.79 | 0.60 |
| aachen | rotterdam | Germany vs Netherlands | 0.77 | 0.87 |
| aachen | al_qurnah | Germany vs Iraq (desert) | 0.88 | 0.91 |
| aachen | tokyo | Germany vs Japan | 0.92 | 0.85 |
| muenster | zanzibar | Germany vs Tanzania | 0.91 | 0.88 |

How to read it:
- The same place scores near 0, so the check does not invent differences.
- Different countries score high (0.77 to 0.92): a different country usually shows up.
- Different cities **in the same country** can score high too (Tokyo vs Kyoto 0.79). So a high score means "looks
  different", which can come from another place, but also from another capture date, season, haze or camera. These
  numbers cannot say which.
- Colour (`stats`) and the encoder (textures and shapes, closer to what is in the image) mostly agree.

These pairs are one city against one city, which is a harsh test. The real check compares production with **all 59
training cities together**, a much wider mix: that is why the 11 held-out val cities score only 0.22. So the question
`domain_check` really answers is: *is production inside the range of images the model was trained on, or outside it?*
Singapore (0.60) is outside, and the "what differs" table says in which direction.

**Is the encoder needed, or can colour alone do it?** The check can describe each image in two ways: the 12 colour
numbers (`stats`, the default) or the encoder (`encoder`: the 512 numbers that an ImageNet-trained resnet34 produces for
the image, a generic description of textures and shapes, not your trained model). The question is whether colour alone
gives almost the same result.

*On your real data: yes.* Every real comparison run in this document, colour against encoder (`k = 10`):

| Comparison | Colour | Encoder | Verdict at 0.5 (colour / encoder) | Difference |
|---|---|---|---|---|
| aachen vs aachen (same city) | 0.03 | 0.02 | passes / passes | 0.01 |
| koeln vs duesseldorf | 0.39 | 0.44 | passes / passes | 0.05 |
| lima vs ica | 0.66 | 0.61 | fails / fails | 0.05 |
| tokyo vs kyoto | 0.79 | 0.60 | fails / fails | **0.19** |
| aachen vs rotterdam | 0.77 | 0.87 | fails / fails | 0.10 |
| aachen vs al_qurnah | 0.88 | 0.91 | fails / fails | 0.03 |
| aachen vs tokyo | 0.92 | 0.85 | fails / fails | 0.07 |
| muenster vs zanzibar | 0.91 | 0.88 | fails / fails | 0.03 |
| train vs val, 150 tiles | 0.11 | 0.16 | passes / passes | 0.05 |
| **train vs Singapore, 150 windows** | **0.59** | **0.60** | fails / fails | 0.01 |
| train vs val (earlier run) | 0.22 | 0.28 | passes / passes | 0.06 |
| train vs Singapore (earlier run, 58 crops) | 0.69 | 0.70 | fails / fails | 0.01 |

**Same verdict in 12 of 12**, scores 0.055 apart on average, at most 0.19 (Tokyo vs Kyoto, where both still fail).
For Singapore the two are within 0.01 of each other.

*Where they do differ: two made-up changes.* 150 train tiles against 150 val tiles changed on purpose *(run here)*:

| train vs | Colour | Encoder | Which one sees it |
|---|---|---|---|
| val as it is (the baseline) | 0.11 | 0.16 | neither: correct, nothing changed |
| val **zoomed 2x** (the middle 208 px enlarged to 416: pixels half the size on the ground, 0.3 m instead of 0.6 m) | **0.16** | **0.60** | only the encoder |
| val **made hazy** (contrast halved, brightness kept) | **0.83** | 0.45 | colour clearly; the encoder only weakly, and would pass it at 0.5 |

How to read it:
- Zooming keeps the colours, so the 12 colour numbers hardly move (0.16). It changes how large houses and roads look,
  which the encoder sees (0.60). A production source with a **different pixel size** is the one thing colour alone
  misses. Enlarging also blurs the image, so this test cannot say whether the encoder reacts to the scale or to the
  blur. Either way, colour misses both.
- Haze is the other way round: colour catches it (0.83), and the encoder is less sure (0.45).
- So the two are not copies of each other. On your data they agree, because Singapore's difference is haze and
  contrast, which shows in the colours, and its pixel size (0.597 m in the crop notes) matches training (0.6 m).

*What colour costs and what the encoder costs* (150 tiles, this Mac):

| | Colour (`stats`) | Encoder |
|---|---|---|
| Time for the features | 1.2 s | 6.7 s |
| Numbers per image | 12 | 512 |
| Needs | numpy | torch, and the ImageNet weights of resnet34 |
| "What differs" table | yes, in words | no: its numbers have no names |

**So: colour alone is enough for your gate today.** It gives the same verdict as the encoder on every real case, it is
about 5 times faster, and it tells you why. Run the encoder as a second opinion **when the image source changes**: a
new satellite or camera, a different zoom level or pixel size, or a different processing of the images. That is the
change colour cannot see.

**Why not use the encoder instead of colour?** Four reasons, all from the tables above:
1. *It misses the change you actually have.* Singapore's difference is haze and contrast. On made-up haze the encoder
   scored 0.45, under the 0.5 limit: an encoder-only gate would have **passed** hazy images that colour fails at 0.83.
2. *It cannot say why.* Its 512 numbers have no names, so there is no "what differs" table. A score of 0.60 with no
   "less contrast in blue" behind it gives you nothing to fix.
3. *It depends on another model.* The numbers come from ImageNet weights of resnet34, which need torch and the weights
   on every machine that runs the gate, and which change if those weights change. The colour numbers are plain
   statistics of the pixels.
4. *It is slower* (6.7 s against 1.2 s for 150 tiles). This is the smallest reason: both are seconds.

Using both together would cover both kinds of change, at the cost of a second score to read. The code supports that
only in the local command (`--feature both`), not in the `domain_check` step.

How to run it with the encoder:
- On your machine: `python -m src.gates.production_shift --prod-dir <folder> --root data/oem_416 --feature both` prints
  both scores, or `python -m src.gates.domain_check ... preflight.domain_shift.feature=encoder clearml.enabled=false`.
- In the pipeline it cannot be switched from the launcher: `preflight.domain_shift.feature` is not in the tunable list
  (`clearml.tunable` in `conf/config.yaml`), so a `--param` for it would not reach the step. Change it in
  `conf/preflight/default.yaml` and commit, or add the key to the tunable list.

**In the pipeline.** The same check runs in two places:

- *Before launch*, on the launcher: `--prod-dir <folder>` prints this report, then launches as usual. With `--prod-stop`
  it refuses to launch (exit code 2, no ClearML task is created) when the score is above `--prod-max-shift`.

  ```
  python -m src.orchestration.pipeline --config pipeline/pipeline_oem.yaml --local --queue kaggle \
      --prod-dir <folder> [--prod-root data/oem_416] [--prod-max-shift 0.5] [--prod-stop] ...
  ```

- *As the step `domain_check`* (`gate_production`): the production images come from
  `preflight.production.clearml_dataset_id` (or `.dir`), so pass `--param preflight.production.clearml_dataset_id=<id>`.
  Without either, the step stops with an error. It prints the same "what differs" table, and saves the gaps in
  `domain_check.json` (key `gaps`) and in the Scalars (`domain/production`, `gap/<row>/<number>`).

With the default `mode: gate`, your Singapore crops (0.60 > 0.5) would fail `domain_check`, and no `train_<class>` step
would be created. To train anyway, knowing that production looks different, pass
`--param preflight.domain_shift.mode=diagnostic`, or raise `max_shift` on purpose.

**Caveats.**
- *Few images.* Windows cut from one image look alike, so under about 100 independent images the score is not firm.
  Your run used 19. The warning calls the score "optimistic", but the direction is not proven: windows from one
  image tend to be each other's neighbours, which pushes the score *up*.
- *Sub-folders are counted.* `list_images` also searches sub-folders. `data/singapore_raw` has 18 crops, but
  `_skipped/dup_tampines_3km.png` was counted as well, which makes 19.
- *Colour only.* `stats` does not look at what is in the image. `--feature encoder` does, but its numbers have no
  names, so there is no "what differs" table for it.
- *Black tiles.* Production windows darker than a mean of 20 are skipped, training tiles are not. Black no-data tiles
  in train stay in (case E in section 2.1).
- *Resolution.* Windows are cut at the production image's own resolution, not resized. If a production pixel covers a
  different area on the ground than a training pixel (0.6 m for the prepared OpenEarthMap data), 416 px covers a
  different area. Colour statistics hardly notice this; encoder features do.

*An earlier run* with a different set of 58 Singapore crops (55 had a usable window) gave the same picture with both
feature types:

| Comparison | Shift score | Features |
|---|---|---|
| train vs val (other cities) | 0.22 | colour numbers |
| **train vs Singapore production** | **0.69** | colour numbers |
| train vs val | 0.28 | encoder |
| **train vs Singapore production** | **0.70** | encoder |

**Check your understanding.** A production folder scores 0.45, so it passes. In "what differs", one number has a
production gap of -1.2, and its baseline gap is -0.05. Should you ignore it?
*Answer:* No. The overall score is under the limit, but that one number is far outside normal variation (about 0.1).
Look at which number it is (for example `std_G`, less contrast in green) and decide whether training should cover it.

### 2.5 Where to see the results
- Task `label_check`: the **Scalars** tab has `preflight/rarity` and `preflight/label_balance`, the **Plots** tab has
  histograms of the shares per class (`preflight/label_balance/<class>`), and the **Artifacts** tab has `preflight` (the
  same as `preflight.json`).
- Task `domain_check`: the **Scalars** tab has `domain/production` (production and `val_baseline` scores, the 12 colour
  gaps `gap/...`, number of images and windows, `passed`), and the **Artifacts** tab has `domain_check` (the same as `domain_check.json`).

## 3. The serving gate: `serve_check.py` and `serve_gate.py`

**The question.** Chisel runs all four models in one server process, with limits (the production pod "Chisel Model": CPU request 4 / limit 8, memory request 16 GiB / limit 32 GiB; section 3.3 explains which of these the gate uses).
Can they run together inside those limits? It tests resources, not accuracy.

### 3.1 `serve_check.py`: the measuring tool
It loads every `.onnx` file in a folder into one process the way the server does, and runs requests through them:
- onnxruntime on CPU with the server's options (2 threads per model, memory arena off),
- a pool of 2 worker threads and one lock per model,
- for each tile and each model: RGB/255 -> run the model -> `postprocess_semantic_masks`.

It reports the time per request (mean and p95), peak memory, and how many CPU cores were busy. It fails (exit code 2)
if peak memory is above `memory_limit_gib - memory_margin_gib` (16 - 2 = 14 GiB; the 2 GiB covers what the check leaves out), or if the p95 time is above `max_request_s` when that is set (it is `null` now).

**A real example** (this Mac, the four OpenEarthMap Unet models together, one 1280 px tile per request):

| Measure | Result |
|---|---|
| time per request | 4.66 s |
| time per model | about 2.3 s each |
| peak memory | 2.80 GiB |
| CPU cores busy | 3.9 |
| verdict | passed (this run was made when the limit was assumed to be 8 GiB; it is 14 GiB now) |

The same check with four SegFormer b0 models took 2.62 s and 5.50 GiB, which is faster but twice the memory. This is why
the gate exists: a model that looks small on disk (15 MB) can still use a lot of memory for its calculations.

Run it by hand: `python -m src.gates.serve_check --models <folder> --tiles 1`.

### 3.2 `serve_gate.py`: the pipeline step
It gets the models, runs `serve_check` in a fresh process (so downloading and exporting don't add to the memory
reading), and reports the numbers to ClearML. `serve.source` in `conf/serve/default.yaml` picks the models:

| `serve.source` | Models used | Step |
|---|---|---|
| `random` | untrained models built from `serve.spec` | `serve_gate_pre`, before training |
| `tasks` | the `onnx_shrunk` files of the `train_<class>` steps of the same pipeline run, found by the tag `pipe: <id>` | `serve_gate_post`, after training |
| `folder` | the `.onnx` files in `serve.folder` | local use |

Untrained models are fine for the first run because speed and memory depend on the architecture and its size, not on what
was learned.

### 3.3 Run it in Docker, with the real limits enforced

On a Mac or a Kaggle notebook nothing enforces the 4 CPU / 16 GiB limits, so a pass there is a rough guide. A **cgroup**
(the Linux kernel's limit on a container's CPU and memory) is what makes the limit real, and `docker run --cpus 4
--memory 16g` creates one. The gate uses the pod's **requests** (guaranteed: CPU 4, memory 16 GiB), not its limits (8 vCPU,
32 GiB, which are only spare capacity). The result now says which kind of run it was: `limits_enforced` is `true` only when both a CPU
and a memory cgroup limit were found (it is also logged to ClearML by `serve_gate`).

The same `serve_check.py` runs inside a small image, built from `docker/serve_check.Dockerfile`. The image pins the
library versions of the real server (`lectern-models/Chisel/poetry.lock`): onnxruntime 1.28.0, numpy 2.5.1,
opencv-python-headless 4.13.0.92. It has no torch and no ClearML.

```
sh docker/serve_check.sh <folder with the .onnx files>          # 4 CPUs, 16 GiB, no swap, 2 GiB margin
sh docker/serve_check.sh <folder> --cpu-limit 2 --memory-limit-gib 4   # other limits
python3 src/gates/serve_runner.py --runner process --models <folder>   # no Docker: a fresh process, exact peak, limits not enforced
```

**How to check it, step by step.**

1. Docker Desktop must be open. Test with `docker info --format '{{.ServerVersion}} cpus={{.NCPU}} mem={{.MemTotal}}'`.
   You should see a version, the number of CPUs and the memory in bytes. "failed to connect to the docker API" means it
   is not running. The memory shown must be bigger than the limit you test, or the virtual machine becomes the limit.
2. Run it from the repo folder, with the models folder in quotes if its path has spaces:
   `sh docker/serve_check.sh "<models folder>"`. The first run builds the image (about 30 s), later runs take about 20 s.
3. Read the end of the output:

   | Line | Good |
   |---|---|
   | `limits_enforced` | **true**: the limits were really in force |
   | `cgroup_cpus`, `cgroup_mem_gib` | 4.0 and 16.0 |
   | `peak_rss_gib` | well under `memory_budget_gib` (14) |
   | `runner` | `docker` |
   | `passed`, `warnings` | true, empty |

4. Break it on purpose: `sh docker/serve_check.sh "<models folder>" --memory-limit-gib 1 --memory-margin-gib 0` gets the
   container killed for memory (exit code 137); the runner turns that into a failed gate (`killed for memory: above 1 GiB`).

| Problem | Cause |
|---|---|
| `failed to connect to the docker API` | Docker Desktop is closed |
| `no .onnx files in /models` | the folder must hold the `*.onnx` files directly |
| a `serve_check_docker.json` appears in the repo | the script writes the result there: delete it, or set `OUT=` |

**A real result.** The four production models in `Chisel/models` (Unet resnet34, one 1280 px tile per request),
Docker Desktop on this Mac:

| | Docker (limits enforced) | The same models on the Mac (no limits) |
|---|---|---|
| onnxruntime | 1.28.0 | 1.31.1 |
| time per request (mean, p95) | 4.53 s, 4.57 s | 4.48 s, 4.52 s |
| peak memory | **1.87 GiB** | 2.45 GiB |
| CPU cores busy | 3.99 | not limited |
| `cgroup_cpus`, `cgroup_mem_gib` | 8.0, 8.0 | none |
| `limits_enforced`, `passed` | true, true | **false**, true |
| warnings | none | "no CPU/memory cgroup limit detected" |

How to read it: both pass, but only the Docker pass counts as the verdict. The two memory numbers differ by 0.6 GiB, and
two things differ at once (onnxruntime version, and Linux vs macOS reading the peak in a different way), so this run
cannot say which one explains it. The Docker number is the one to trust: it has the server's library versions.

**Breaking it on purpose.** The same run with `MEM=1g`: the container is killed by the kernel (exit code **137**) while it
runs the requests, after loading at 0.71 GiB, and no result is written. Peak memory was 1.87 GiB, above 1 GiB. This is
what the server would do at its limit, so exit 137 means "out of memory", not a bug in the check.

**The two moments to run it.**

1. *Before you launch the pipeline* (untrained models, to see that the architectures fit). Export one untrained ONNX
   file per class, then check the folder:

   ```
   for c in building road water vegetation; do
     python -m src.export_onnx --random --data $c --architecture unet --encoder resnet34_imagenet --out untrained/$c.onnx
   done
   sh docker/serve_check.sh untrained
   ```

   *(run here, 26 s for the four exports, about 20 s for the check)*: peak memory **1.59 GiB**, request 4.56 s (p95 4.60 s),
   `cgroup_cpus` 8.0, `cgroup_mem_gib` 8.0, `limits_enforced` true, `passed` true. It is the same question as
   `serve_gate_pre`, with the limits really enforced. Use the architecture and encoder of each class in
   `pipeline/pipeline.yaml`.

2. *Before you deploy* (the trained models: **the real verdict**). From each `train_<class>` task in ClearML, download
   the artifacts `onnx_shrunk` (the file production gets) and `onnx_meta`, and save them as `<class>.onnx` and
   `<class>.onnx.json` in one folder: this is what `serve_gate_post` does (`models_from_pipeline` in `serve_gate.py`).
   Then `sh docker/serve_check.sh <folder>`. *(Not run here: it needs the task ids of a finished pipeline. The run in
   the table above used the four models already in `Chisel/models`.)*

The two memory numbers differ (1.59 GiB untrained, 1.87 GiB for the trained models in `Chisel/models`), so the first
check is a rough guide for the architecture and the second is the one to trust.

**What Docker does not fix.**
- The container here is `aarch64` (this Mac). If the production server is x86, the time is only a rough guide, because
  the CPUs differ. The memory is the more reliable number.
- Docker Desktop runs in a virtual machine (17.5 GiB here). The limit is only real if that machine has more than the
  limit you set.
- A Kaggle notebook cannot start containers. There `serve.runner: auto` falls back to a fresh process: the peak memory is
  still exact and the same rule applies (peak <= 16 - 2 = 14 GiB), but the result says `limits_enforced: false`, so nothing
  was killed or throttled. Run `docker/serve_check.sh` before you deploy.

**Where the check runs: `serve_runner.py`.** `serve_check.py` measures; `src/gates/serve_runner.py` starts it, with the SAME
arguments either way, and Docker only adds a prefix:

```
check_args (built once) ──┬─ process: python -m src.gates.serve_check <args>            exact peak, limits not enforced
                          └─ docker:  docker run --cpus 4 --memory 16g ... <image> <args>   limits enforced, a memory kill = failed gate
```

`serve.runner` is `auto` (Docker if `docker info` answers, else a fresh process), `docker` (or stop with a clear message) or
`process`. The result carries `runner`. `docker/serve_check.sh` is a one-line wrapper of `serve_runner.py --runner docker`, and
needs only the standard library on the host.

### 3.4 Limits of this check
- It is only meaningful in a container that enforces the real limits (section 3.3). On a Kaggle agent or a Mac it reports
  a warning, "no CPU/memory cgroup limit detected", `limits_enforced` is `false`, and the numbers are a rough guide.
- It uses random-noise tiles, so it says nothing about the quality of the predictions.
- It does not cover decoding the image, the alpha mask, choosing between classes, colouring or encoding the PNG that the
  real server does.

## 4. If a gate fails

| What failed | Likely cause | What to do |
|---|---|---|
| `domain_check`: production shift_score above 0.5 | production images look different from the training data (a different city, camera, season or format) | compare with the logged `val_baseline`; add training data that looks like production, or accept it knowingly (`preflight.domain_shift.mode=diagnostic`). The score does not say how accurate the model is |
| `domain_check`: "needs production images" | `preflight.production.clearml_dataset_id` / `.dir` not set | pass `--param preflight.production.clearml_dataset_id=<id>` |
| `label_check`: rarity flagged | a class is in too few tiles, or covers too few pixels, in one split | in `diagnostic` mode it doesn't stop. Pick a dataset or split where the class is more common, or accept a noisier score for it |
| `label_check`: label balance violation | a class is much rarer or commoner in val | in `diagnostic` mode it doesn't stop; check whether the split is lopsided |
| `train.py` (run on its own): shift_score above 0.5 | val looks too different from train (a region split with very different cities, or a bad split) | look at the train and val side scores; change the split, or raise `max_shift` on purpose |
| `serve_gate_pre`: memory above the limit | the architecture is too big for the server | choose a smaller architecture or encoder before training |
| `serve_gate_post`: no ONNX model found | a `train_<class>` step has not completed, or has no `onnx` artifact | check that step first |

The code that explains all of this: `src/gates/preflight.py` and `src/gates/production_shift.py` (checks),
`src/gates/domain_check.py`, `src/gates/label_check.py` and `src/gates/serve_gate.py` (steps), `src/gates/serve_check.py`
(measurement), `docker/serve_check.sh` (the same measurement with enforced limits), `conf/preflight/default.yaml` and
`conf/serve/default.yaml` (limits).
