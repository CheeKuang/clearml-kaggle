"""The pipeline plan: two gates, then one train step per class, then serve_gate_post. plan() and --dry-run only:
nothing touches ClearML.

  python -m pytest tests/test_pipeline_plan.py"""
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.orchestration.pipeline import plan  # noqa: E402

GATES = ["domain_check", "serve_gate_pre"]   # the plan() no longer has label_check; every train step waits for both

YAMLS = ["pipeline/pipeline.yaml", "pipeline/pipeline_oem.yaml", "pipeline/pipeline_oem_segformer.yaml"]


@pytest.mark.parametrize("yaml", YAMLS)
def test_two_gates_then_the_train_steps_then_serve_gate_post(yaml):
    steps = {s["name"]: s for s in plan(OmegaConf.load(ROOT / yaml))}
    assert [name for name, s in steps.items() if not s["parents"]] == GATES
    assert all(steps[g]["parents"] == [] for g in GATES)                       # the gates run first, side by side
    trains = [s for name, s in steps.items() if name.startswith("train_")]
    assert trains and all(s["parents"] == GATES for s in trains)               # every train step waits for both gates
    assert steps["serve_gate_post"]["parents"] == [s["name"] for s in trains]
    assert len(steps) == len(GATES) + len(trains) + 1


@pytest.mark.parametrize("yaml", YAMLS)
def test_dry_run_needs_no_dataset_id(yaml):
    r = subprocess.run([sys.executable, "-m", "src.orchestration.pipeline", "--config", yaml, "--dry-run"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "train_road" in r.stdout and "leakage" not in r.stdout


def test_a_real_launch_still_needs_the_training_dataset_id():
    r = subprocess.run([sys.executable, "-m", "src.orchestration.pipeline", "--config", "pipeline/pipeline.yaml"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "data.clearml_dataset_id is not set" in (r.stdout + r.stderr)


@pytest.mark.parametrize("yaml", ["pipeline/pipeline_oem.yaml", "pipeline/pipeline_oem_segformer.yaml"])
def test_oem_vegetation_is_trees_only(yaml):
    """Vegetation = OEM id 5 (tree) only; oem_vegetation also holds id 7 (agriculture = farmland), which is not the
    definition ("dense forest, hide and deploy", decided 2026-11-13)."""
    data = OmegaConf.load(ROOT / yaml).classes.vegetation.data
    assert data == "oem_vegetation_tree"
    assert list(OmegaConf.load(ROOT / "conf/data" / f"{data}.yaml").classes.vegetation) == [5]


def test_oem_pipeline_uses_the_best_model_per_class():
    """Measured on OEM val and in the Singapore A/B (2026-11): SegFormer b0 wins water clearly; Unet/resnet34 wins
    road and building; vegetation (tree) stays Unet. The serve gate then sizes exactly this set."""
    cfg = OmegaConf.load(ROOT / "pipeline/pipeline_oem.yaml")
    assert {name: (c.architecture, c.encoder) for name, c in cfg.classes.items()} == {
        "building": ("unet", "resnet34_imagenet"), "road": ("unet", "resnet34_imagenet"),
        "water": ("segformer", "mit_b0_imagenet"), "vegetation": ("unet", "resnet34_imagenet")}
    spec = next(s for s in plan(cfg) if s["name"] == "serve_gate_pre")["parameter_override"]["Overrides/serve.spec"]
    assert "water=segformer:mit_b0_imagenet" in spec and "road=unet:resnet34_imagenet" in spec


def test_sweep_range_reaches_below_the_lowest_threshold_chosen_so_far():
    """Water's best threshold sat on the old bottom (0.30); the range must start lower so a best value is never cut off."""
    t = OmegaConf.load(ROOT / "conf/config.yaml").sweep.thresholds
    assert t.start <= 0.10 and t.stop >= 0.90


@pytest.mark.parametrize("yaml", ["pipeline/pipeline_oem.yaml", "pipeline/pipeline_oem_segformer.yaml"])
def test_domain_check_only_reports_until_there_are_100_production_images(yaml):
    steps = {s["name"]: s for s in plan(OmegaConf.load(ROOT / yaml))}
    assert steps["domain_check"]["parameter_override"]["Overrides/preflight.domain_shift.mode"] == "diagnostic"


@pytest.mark.parametrize("yaml", ["pipeline/pipeline_oem.yaml", "pipeline/pipeline_oem_segformer.yaml"])
def test_domain_check_gets_the_production_dataset(yaml):
    """Without production images domain_check exits at once, and no train step could ever start."""
    steps = {s["name"]: s for s in plan(OmegaConf.load(ROOT / yaml))}
    assert steps["domain_check"]["parameter_override"]["Overrides/preflight.production.clearml_dataset_id"]
