"""The serve check's gate rule and WHERE it runs (src/gates/serve_check.py, src/gates/serve_runner.py).

  .venv/bin/python -m pytest tests/test_serve_runner.py

Docker is faked in most tests, so they run anywhere; the last two use the real Docker and are skipped when it is not running."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.gates import serve_check, serve_runner  # noqa: E402

SETTINGS = dict(tiles=1, size=1280, repeats=3, workers=2, intra=2, cpu_limit=4, memory_limit_gib=16, memory_margin_gib=2,
                max_request_s=None)
SERVE_YAML = OmegaConf.load(ROOT / "conf/serve/default.yaml")


def measured(peak: float) -> dict:
    return {"cgroup_cpus": 4.0, "cgroup_mem_gib": 16.0, "peak_rss_gib": peak, "request_p95_s": 1.0, "tiles_per_request": 1}


# ---------------------------------------------------------------------------------------------------------------------
# the gate rule: peak memory <= memory request - margin (inclusive)
# ---------------------------------------------------------------------------------------------------------------------

def test_exactly_the_budget_passes_and_anything_above_fails():
    assert serve_check.evaluate(measured(14.00), 4, 16, 2, None)["passed"]                      # inclusive
    over = serve_check.evaluate(measured(14.01), 4, 16, 2, None)
    assert not over["passed"] and "14 GiB" in over["violations"][0] and "16 GiB memory request - 2 GiB margin" in over["violations"][0]


def test_the_budget_is_in_the_result_and_the_old_8_gib_is_gone():
    assert serve_check.evaluate(measured(2.0), 4, 16, 2, None)["memory_budget_gib"] == 14
    assert serve_check.evaluate(measured(9.0), 4, 16, 2, None)["passed"]                         # 9 GiB failed under the old 8 GiB limit


def test_a_slow_request_fails_only_when_a_limit_is_set():
    slow = {**measured(2.0), "request_p95_s": 50.0}
    assert serve_check.evaluate(slow, 4, 16, 2, None)["passed"]
    assert not serve_check.evaluate(slow, 4, 16, 2, 30.0)["passed"]


def test_without_container_limits_the_result_says_they_were_not_enforced():
    res = serve_check.evaluate({**measured(2.0), "cgroup_cpus": None, "cgroup_mem_gib": None}, 4, 16, 2, None)
    assert res["passed"] and not res["limits_enforced"] and len(res["warnings"]) == 2


@pytest.mark.parametrize("parser, names", [(serve_check.parser, ["--models", "x"]), (serve_runner.parser, ["--models", "x"])])
def test_the_command_line_defaults_are_the_values_of_conf_serve(parser, names):
    a = parser().parse_args(names)
    for key in ("cpu_limit", "memory_limit_gib", "memory_margin_gib", "tiles", "repeats", "workers", "intra", "max_request_s"):
        assert getattr(a, key) == SERVE_YAML[key], key
    assert getattr(a, "size") == SERVE_YAML.tile_size


def test_the_production_pod_numbers_are_in_the_config():
    assert (SERVE_YAML.cpu_limit, SERVE_YAML.memory_limit_gib, SERVE_YAML.memory_margin_gib) == (4, 16, 2)
    assert SERVE_YAML.runner == "auto"
    for yaml in ("pipeline/pipeline.yaml", "pipeline/pipeline_oem.yaml", "pipeline/pipeline_oem_segformer.yaml"):
        params = OmegaConf.load(ROOT / yaml).serve_params
        assert (params["serve.cpu_limit"], params["serve.memory_limit_gib"], params["serve.memory_margin_gib"]) == (4, 16, 2), yaml


# ---------------------------------------------------------------------------------------------------------------------
# the template: the same arguments, two prefixes
# ---------------------------------------------------------------------------------------------------------------------

def test_check_args_are_the_same_for_every_runner_and_leave_out_unset_values():
    args = serve_runner.check_args("/m", "/o.json", cpu_limit=4, memory_limit_gib=16, max_request_s=None)
    assert args == ["--models", "/m", "--out", "/o.json", "--mode", "diagnostic", "--cpu-limit", "4", "--memory-limit-gib", "16"]


def test_the_docker_command_enforces_cpu_memory_and_no_swap_with_the_same_arguments():
    command = serve_runner.docker_command(Path("/models"), Path("/work"), **SETTINGS)
    assert command[:7] == ["docker", "run", "--rm", "--cpus=4", "--memory=16g", "--memory-swap=16g", "-v"]
    assert command[7:9] == ["/models:/models:ro", "-v"] and command[9] == "/work:/out" and command[10] == serve_runner.IMAGE
    assert command[11:] == serve_runner.check_args("/models", "/out/result.json", **SETTINGS)            # the template


def test_the_process_command_runs_the_same_check_without_docker():
    command = serve_runner.process_command(Path("/models"), Path("/work"), **SETTINGS)
    assert command[1:3] == ["-m", "src.gates.serve_check"] and "--memory-margin-gib" in command and "docker" not in command


# ---------------------------------------------------------------------------------------------------------------------
# which runner is used (Docker faked)
# ---------------------------------------------------------------------------------------------------------------------

@pytest.fixture
def fake(monkeypatch, tmp_path):
    """No real subprocess: record the commands; each `run` of the check writes `result` where the runner looks for it."""
    state = {"commands": [], "docker": True, "code": 0, "result": {"passed": True, "violations": [], "limits_enforced": False}}

    def run(command, **kwargs):
        state["commands"].append(command)
        if command[0] != "docker" or command[1] == "run":
            out = command[command.index("--out") + 1]
            out = out.replace("/out", str(tmp_path / "out"), 1) if out.startswith("/out") else out
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            if state["code"] == 0:
                Path(out).write_text(json.dumps(state["result"]))
        return subprocess.CompletedProcess(command, state["code"])

    monkeypatch.setattr(serve_runner.subprocess, "run", run)
    monkeypatch.setattr(serve_runner, "docker_available", lambda: state["docker"])
    return state


def test_auto_uses_docker_when_it_answers(fake, tmp_path):
    res = serve_runner.run(tmp_path / "m", tmp_path / "out", "auto", **SETTINGS)
    assert res["runner"] == "docker" and fake["commands"][0][:2] == ["docker", "build"] and fake["commands"][1][:2] == ["docker", "run"]


def test_auto_falls_back_to_a_fresh_process_without_docker(fake, tmp_path):
    fake["docker"] = False
    res = serve_runner.run(tmp_path / "m", tmp_path / "out", "auto", **SETTINGS)
    assert res["runner"] == "process" and len(fake["commands"]) == 1 and "src.gates.serve_check" in fake["commands"][0]


def test_runner_docker_without_docker_stops_with_a_clear_message(fake, tmp_path):
    fake["docker"] = False
    with pytest.raises(SystemExit, match="Docker does not answer"):
        serve_runner.run(tmp_path / "m", tmp_path / "out", "docker", **SETTINGS)
    assert fake["commands"] == []


def test_runner_process_never_touches_docker(fake, tmp_path):
    assert serve_runner.run(tmp_path / "m", tmp_path / "out", "process", **SETTINGS)["runner"] == "process"
    assert all(c[0] != "docker" for c in fake["commands"])


def test_a_container_killed_for_memory_is_a_failed_gate_not_a_crash(fake, tmp_path):
    fake["code"] = serve_runner.MEMORY_KILLED
    res = serve_runner.run(tmp_path / "m", tmp_path / "out", "docker", **SETTINGS)
    assert not res["passed"] and res["limits_enforced"] and "killed for memory: above 16 GiB" in res["violations"][0]


def test_any_other_failure_of_the_check_is_an_error(fake, tmp_path):
    fake["code"] = 1
    with pytest.raises(SystemExit, match="exited with code 1"):
        serve_runner.run(tmp_path / "m", tmp_path / "out", "process", **SETTINGS)


def test_an_unknown_runner_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="runner must be one of"):
        serve_runner.run(tmp_path, tmp_path, "kubernetes", **SETTINGS)


# ---------------------------------------------------------------------------------------------------------------------
# the real Docker (skipped when it is not running)
# ---------------------------------------------------------------------------------------------------------------------

real_docker = pytest.mark.skipif(not serve_runner.docker_available(), reason="Docker is not running")


@pytest.fixture
def tiny_models(tmp_path):
    from tests.test_singapore_tools import brightness_model
    folder = tmp_path / "models"
    folder.mkdir()
    brightness_model(folder / "road.onnx")
    return folder


@real_docker
def test_real_docker_runs_the_check_with_the_limits_enforced(tiny_models, tmp_path):
    res = serve_runner.run(tiny_models, tmp_path / "out", "docker", **{**SETTINGS, "repeats": 1})
    assert res["runner"] == "docker" and res["passed"] and res["limits_enforced"]
    assert res["cgroup_cpus"] == 4.0 and res["cgroup_mem_gib"] == 16.0 and res["memory_budget_gib"] == 14


@real_docker
def test_real_docker_fails_a_model_set_that_does_not_fit(tiny_models, tmp_path):
    """0.1 GiB is less than Python + onnxruntime need: the container is killed (or measured above the budget)."""
    res = serve_runner.run(tiny_models, tmp_path / "out", "docker", **{**SETTINGS, "repeats": 1, "memory_limit_gib": 0.1, "memory_margin_gib": 0})
    assert not res["passed"] and res["violations"]
