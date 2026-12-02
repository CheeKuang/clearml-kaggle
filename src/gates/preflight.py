"""The data gate: are two splits (normally train and val) alike enough to trust the scores? Three checks:

  domain_shift    do the images of the two splits look alike?   (k-NN interleaving of per-image features)
  rarity          is each class common enough, in EACH split, to learn and to be scored on?
  label_balance   does each class cover a similar share of the pixels in both splits?   (Wasserstein distance)

Each check has a mode (conf/preflight/default.yaml): `gate` fails the run on a violation, `diagnostic` only reports.
Every score is logged either way. Used by src/gates/label_check.py (rarity + balance), src/gates/production_shift.py
(the same shift test against production images) and, if preflight.enabled, at the start of src/training/train.py.
The maths of each check is worked by hand in docs/GATES_EXPLAINED.md.

Words used below:
  reference / candidate   the two splits compared (preflight.reference_split / candidate_split: train / val)
  shift_score             0 = the two sets are perfectly mixed, 1 = they are fully separated
  ratio                   a class's share of a tile's pixels (0.032 = 3.2 %)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from ..common.clearml_utils import fail_gate
from ..data.tiles import TileDataset, class_ratios

HISTOGRAM_BINS = 20                          # bars of the label-balance histograms sent to ClearML


class PreflightFailed(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------------------
# The three scores (pure functions: numbers in, numbers out)
# ---------------------------------------------------------------------------------------------------------------------

def knn_interleaving(fa: np.ndarray, fb: np.ndarray, k: int) -> dict:
    """How often a sample's k nearest neighbours come from the OTHER split, vs. what a perfect mix would give.
    shift_score: 0 = interleaved, 1 = fully separated."""
    # np.vstack glues the two piles into one array; StandardScaler gives every feature zero mean and unit variance
    features = StandardScaler().fit_transform(np.vstack([fa, fb]))
    split = np.r_[np.zeros(len(fa), int), np.ones(len(fb), int)]          # 0 = reference, 1 = candidate
    k = min(k, len(features) - 1)                                          # k cannot exceed the other samples available
    neighbours = NearestNeighbors(n_neighbors=k + 1).fit(features).kneighbors(features, return_distance=False)
    neighbours = neighbours[:, 1:]                                         # drop the sample itself
    other = (split[neighbours] != split[:, None]).mean(1)                  # share of neighbours from the other split
    # that share if the splits were mixed: np.where picks, per sample, the size of the OTHER split
    # (len(fb) for a reference sample, len(fa) for a candidate one)
    expected = np.where(split == 0, len(fb), len(fa)) / (len(features) - 1)

    def shift(rows) -> float:
        return float(np.clip(1 - other[rows].mean() / expected[rows].mean(), 0, 1))

    return {"other_domain_neighbour_frac": float(other.mean()), "expected_if_mixed": float(expected.mean()),
            "shift_score": shift(slice(None)), "shift_score_ref": shift(split == 0),
            "shift_score_cand": shift(split == 1), "k": int(k)}


def label_balance(ra: np.ndarray, rb: np.ndarray) -> dict:
    """One class, two splits: `ra`, `rb` = its pixel share per tile in each. The Wasserstein distance compares the two
    whole distributions; ratio_gap_rel compares their means (0.5 = one mean is half the other)."""
    mean_a, mean_b = float(ra.mean()), float(rb.mean())
    return {"wasserstein": float(wasserstein_distance(ra, rb)), "mean_ratio_ref": mean_a, "mean_ratio_cand": mean_b,
            "ratio_gap_rel": float(abs(mean_a - mean_b) / max(mean_a, mean_b, 1e-12)),
            "empty_tile_frac_ref": float((ra == 0).mean()), "empty_tile_frac_cand": float((rb == 0).mean())}


def class_rarity(r: np.ndarray) -> dict:
    """How rare is one class in one split? `r` = its pixel share per tile. tile_frac = share of the tiles that
    contain the class at all, tiles_with = how many, mean_ratio = its average pixel share."""
    return {"tiles": int(len(r)), "tiles_with": int((r > 0).sum()), "tile_frac": float((r > 0).mean()),
            "mean_ratio": float(r.mean())}


# ---------------------------------------------------------------------------------------------------------------------
# Image features for the shift test
# ---------------------------------------------------------------------------------------------------------------------

def stats_features(ds) -> np.ndarray:
    """Per-channel mean, std, 5th and 95th percentile of every image (preflight.domain_shift.feature=stats)."""
    features = []
    for i in range(len(ds)):
        pixels = ds.image(i).reshape(ds.c.in_channels, -1)
        features.append(np.r_[pixels.mean(1), pixels.std(1), np.percentile(pixels, 5, 1), np.percentile(pixels, 95, 1)])
    return np.asarray(features)


def encoder_features(ds, cfg) -> np.ndarray:
    """Pooled features of the deepest encoder stage (preflight.domain_shift.feature=encoder)."""
    import torch

    from ..model_factory import build_model

    encoder = build_model(cfg).encoder.eval()
    with torch.no_grad():
        return np.asarray([encoder(torch.from_numpy(ds.image(i))[None])[-1].mean((2, 3)).squeeze(0).numpy()
                           for i in range(len(ds))])


# ---------------------------------------------------------------------------------------------------------------------
# Running the checks
# ---------------------------------------------------------------------------------------------------------------------

class _Results:
    """Collects each check's outcome, logs its scores, and remembers which `gate` checks failed."""

    def __init__(self, reporter):
        self.reporter, self.by_check, self.failures = reporter, {}, []

    def record(self, name, check_cfg, scores: dict, violations: list[str]) -> None:
        passed = not violations
        for key, value in scores.items():
            self.reporter.scalar(f"preflight/{name}", key, value, 0)
            self.reporter.single(f"preflight/{name}/{key}", value)
        self.reporter.scalar(f"preflight/{name}", "passed", float(passed), 0)
        self.by_check[name] = {"mode": check_cfg.mode, "passed": passed, "scores": scores, "violations": violations}
        print(f"[preflight] {name}: mode={check_cfg.mode} passed={passed} {violations or ''}")
        if not passed and check_cfg.mode == "gate":
            self.failures.append(f"{name}: {'; '.join(violations)}")


def _check_domain_shift(cfg, ref_ds, cand_ds, results: _Results) -> None:
    d = cfg.preflight.domain_shift
    features = (lambda ds: encoder_features(ds, cfg)) if d.feature == "encoder" else stats_features
    s = knn_interleaving(features(ref_ds), features(cand_ds), d.k)
    violations = [f"shift_score {s['shift_score']:.3f} > {d.max_shift}"] if s["shift_score"] > d.max_shift else []
    results.record("domain_shift", d, s, violations)


def _check_rarity(rarity, names, ratios_ref, ratios_cand, results: _Results) -> None:
    """Every class, in BOTH splits: enough tiles contain it (min_tile_frac) and it covers enough pixels
    (min_mean_ratio)."""
    scores, violations = {}, []
    one_class = len(names) == 1
    for c, class_name in enumerate(names):
        tag = "" if one_class else f"[{class_name}] "
        for split, r in (("reference", ratios_ref[:, c]), ("candidate", ratios_cand[:, c])):
            sc = class_rarity(r)
            scores.update({(f"{split}/{k}" if one_class else f"{class_name}/{split}/{k}"): v for k, v in sc.items()})
            if sc["tile_frac"] < rarity.min_tile_frac:
                violations.append(f"{tag}{split}: only {sc['tiles_with']} of {sc['tiles']} tiles "
                                  f"({sc['tile_frac']:.1%}) contain the class, below {rarity.min_tile_frac:.0%}")
            if sc["mean_ratio"] < rarity.min_mean_ratio:
                violations.append(f"{tag}{split}: the class covers {sc['mean_ratio']:.2%} of the pixels on average, "
                                  f"below {rarity.min_mean_ratio:.0%}")
    results.record("rarity", rarity, scores, violations)


def _check_label_balance(balance, names, ratios_ref, ratios_cand, reporter, results: _Results) -> None:
    """Every class on its own: the two splits' pixel-share distributions (Wasserstein) and means (ratio gap)."""
    scores, violations = {}, []
    one_class = len(names) == 1
    for c, class_name in enumerate(names):
        ra, rb = ratios_ref[:, c], ratios_cand[:, c]
        sc = label_balance(ra, rb)
        scores.update({(k if one_class else f"{class_name}/{k}"): v for k, v in sc.items()})
        tag = "" if one_class else f"[{class_name}] "
        if sc["wasserstein"] > balance.max_wasserstein:
            violations.append(f"{tag}wasserstein {sc['wasserstein']:.4f} > {balance.max_wasserstein}")
        if balance.max_ratio_gap is not None and sc["ratio_gap_rel"] > balance.max_ratio_gap:
            violations.append(f"{tag}ratio_gap_rel {sc['ratio_gap_rel']:.3f} > {balance.max_ratio_gap}")
        bins = np.linspace(0, max(ra.max(), rb.max(), 1e-6), HISTOGRAM_BINS + 1)
        for split, r in (("reference", ra), ("candidate", rb)):
            reporter.histogram(f"preflight/label_balance/{class_name}", split, np.histogram(r, bins)[0], 0,
                               xlabels=[f"{x:.3f}" for x in bins[:-1]])
    results.record("label_balance", balance, scores, violations)


def run_preflight(cfg, reporter, ref_ds, cand_ds, out_dir: Path) -> dict:
    """Run the enabled checks on two datasets, write preflight.json, and raise PreflightFailed when a `gate` check
    failed. Returns {check name: {mode, passed, scores, violations}}."""
    p = cfg.preflight
    results = _Results(reporter)

    if p.domain_shift.enabled:
        _check_domain_shift(cfg, ref_ds, cand_ds, results)

    rarity = p.get("rarity")
    if p.label_balance.enabled or (rarity and rarity.enabled):
        ratios_ref, ratios_cand = class_ratios(ref_ds), class_ratios(cand_ds)           # (tiles, classes)
        names = ref_ds.class_names
    if rarity and rarity.enabled:                       # is a class too rare to learn or to be scored on?
        _check_rarity(rarity, names, ratios_ref, ratios_cand, results)
    if p.label_balance.enabled:
        _check_label_balance(p.label_balance, names, ratios_ref, ratios_cand, reporter, results)

    (out_dir / "preflight.json").write_text(json.dumps(results.by_check, indent=2))
    if reporter.task is not None:
        reporter.task.upload_artifact("preflight", artifact_object=results.by_check)
    if results.failures:
        raise PreflightFailed(" | ".join(results.failures))
    return results.by_check


def gate_preflight(cfg, task, reporter, root: Path, out_dir: Path) -> dict:
    """Sample both splits (preflight.max_samples tiles each) and run the checks; a violated `gate` fails the Task and
    exits with code 2."""
    p, splits = cfg.preflight, cfg.data.splits
    ref, cand = (TileDataset(root, splits[s], cfg, limit=p.max_samples, seed=cfg.seed)
                 for s in (p.reference_split, p.candidate_split))
    try:
        return run_preflight(cfg, reporter, ref, cand, out_dir)
    except PreflightFailed as e:
        fail_gate(task, "preflight_gate", str(e))
