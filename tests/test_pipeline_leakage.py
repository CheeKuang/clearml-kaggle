"""The pipeline plan has the leakage gate, and the launcher refuses without the frozen test dataset (also for --dry-run).
Everything here is --dry-run or plan(): nothing touches ClearML.

  python -m pytest tests/test_pipeline_leakage.py"""
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.orchestration.pipeline import plan  # noqa: E402

YAMLS = ["pipeline/pipeline.yaml", "pipeline/pipeline_oem.yaml", "pipeline/pipeline_oem_segformer.yaml"]


def _run(*args):
    return subprocess.run([sys.executable, "-m", "src.orchestration.pipeline", *args], cwd=ROOT, capture_output=True, text=True)


@pytest.mark.parametrize("yaml", YAMLS)
def test_every_train_step_waits_for_the_leakage_gate(yaml):
    steps = {s["name"]: s for s in plan(OmegaConf.load(ROOT / yaml))}
    assert steps["leakage_check"]["base_task_name"] == "leakage-check" and steps["leakage_check"]["parents"] == []
    assert steps["leakage_check"]["parameter_override"]["Overrides/leakage.mode"] == "gate"
    trains = [s for n, s in steps.items() if n.startswith("train_")]
    assert trains and all("leakage_check" in s["parents"] for s in trains)
    assert "leakage_check" not in steps["serve_gate_post"]["parents"]            # it gates training, nothing after it


@pytest.mark.parametrize("yaml", YAMLS)
def test_dry_run_without_the_test_dataset_refuses(yaml):
    r = _run("--config", yaml, "--dry-run")
    assert r.returncode != 0 and "data.clearml_test_dataset_id is not set" in (r.stdout + r.stderr)
    assert "train_" not in r.stdout                                              # it never got as far as printing a plan


def test_dry_run_with_it_prints_the_plan_and_the_id_reaches_every_step():
    r = _run("--config", "pipeline/pipeline_oem.yaml", "--dry-run", "--param", "data.clearml_test_dataset_id=TESTID")
    assert r.returncode == 0, r.stderr
    assert "leakage_check" in r.stdout and "train_road" in r.stdout and "serve_gate_post" in r.stdout
    n_steps = len(plan(OmegaConf.load(ROOT / "pipeline/pipeline_oem.yaml")))                # 4 gates + 4 trains + serve_gate_post = 9
    assert r.stdout.count("'Overrides/data.clearml_test_dataset_id': 'TESTID'") == n_steps


def test_the_gate_mode_can_be_changed_from_the_command_line_and_from_yaml():
    r = _run("--config", "pipeline/pipeline_oem.yaml", "--dry-run", "--param", "data.clearml_test_dataset_id=T",
             "--leakage-param", "leakage.mode=diagnostic")
    assert r.returncode == 0 and "'Overrides/leakage.mode': 'diagnostic'" in r.stdout


def test_the_train_dataset_check_is_unchanged_it_still_comes_after_dry_run():
    r = _run("--config", "pipeline/pipeline_oem.yaml", "--dry-run", "--param", "data.clearml_test_dataset_id=T")
    assert r.returncode == 0                                                     # dry-run still works without data.clearml_dataset_id
