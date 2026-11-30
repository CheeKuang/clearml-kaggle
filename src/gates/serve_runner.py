"""WHERE does the serve check run: inside Docker with the production limits enforced, or in a fresh process.

  python3 src/gates/serve_runner.py --models <folder with the .onnx files> [--runner auto|docker|process] [--out result.json]

Both runners run the SAME check (src/gates/serve_check.py) with the SAME arguments; Docker only adds a prefix that enforces
the limits. One function, `run`, is used by the ClearML step (src/gates/serve_gate.py) and by this command line:

    the check's arguments (check_args, built once)
        ├─ process:  python -m src.gates.serve_check <arguments>                              exact peak memory, limits NOT enforced
        └─ docker:   docker run --cpus --memory --memory-swap ... chisel-serve-check <arguments>   limits enforced, an out-of-memory kill = fail

  auto     Docker if `docker info` answers, otherwise a fresh process (what to use on Kaggle, where there is no Docker)
  docker   Docker, or stop with a clear message when it does not answer
  process  always a fresh process (needs onnxruntime in this Python)

The limits are those of the production pod "Chisel Model" (conf/serve/default.yaml): CPU request 4 / limit 8 vCPU, memory
request 16 / limit 32 GiB. This file needs only the standard library, so `--runner docker` works on a machine that has Docker
but no onnxruntime; the check itself runs inside the image (docker/serve_check.Dockerfile).

Words used below:
  runner      how the check is started: in Docker or in a fresh process
  enforced    the container really has the CPU / memory limits, so a model set that is too big is killed, not just measured
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
IMAGE = "chisel-serve-check"
DOCKERFILE = "docker/serve_check.Dockerfile"
RUNNERS = ("auto", "docker", "process")
MEMORY_KILLED = 137                          # exit code of a container the kernel killed for memory (128 + SIGKILL)
GATE_FAILED_EXIT_CODE = 2


# ---------------------------------------------------------------------------------------------------------------------
# The template: one list of arguments, two ways to start it
# ---------------------------------------------------------------------------------------------------------------------

def check_args(models: str, out: str, **settings) -> list[str]:
    """The arguments of src/gates/serve_check.py, the SAME for every runner: cpu_limit=4 -> ["--cpu-limit", "4"].
    A setting that is None is left out. The check always runs in `diagnostic` mode: the caller decides pass or fail."""
    args = ["--models", models, "--out", out, "--mode", "diagnostic"]
    for key, value in settings.items():
        if value is not None:
            args += [f"--{key.replace('_', '-')}", str(value)]
    return args


def process_command(model_dir: Path, out_dir: Path, **settings) -> list[str]:
    return [sys.executable, "-m", "src.gates.serve_check", *check_args(str(model_dir), str(out_dir / "result.json"), **settings)]


def docker_command(model_dir: Path, out_dir: Path, **settings) -> list[str]:
    """The `docker run` of the check. --memory-swap = --memory: no swap, so the container cannot spill past the limit to disk."""
    memory = f"{settings['memory_limit_gib']:g}g"
    return ["docker", "run", "--rm", f"--cpus={settings['cpu_limit']:g}", f"--memory={memory}", f"--memory-swap={memory}",
            "-v", f"{model_dir}:/models:ro", "-v", f"{out_dir}:/out",
            IMAGE, *check_args("/models", "/out/result.json", **settings)]


def docker_available() -> bool:
    """True when Docker is installed AND running (`docker info` answers)."""
    if not shutil.which("docker"):
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=30).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def run(model_dir: Path, out_dir: Path, runner: str = "auto", **settings) -> dict:
    """Check every .onnx in `model_dir` with `runner`. `settings` are the arguments of serve_check (tiles, size, repeats,
    workers, intra, cpu_limit, memory_limit_gib, memory_margin_gib, max_request_s). Returns the check's result dict plus
    "runner": "docker" | "process". A container killed for memory returns passed=False, not an error."""
    if runner not in RUNNERS:
        raise SystemExit(f"runner must be one of {RUNNERS}, not {runner!r}")
    model_dir, out_dir = Path(model_dir).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    result_file = out_dir / "result.json"
    result_file.unlink(missing_ok=True)

    have_docker = runner != "process" and docker_available()
    if runner == "docker" and not have_docker:
        raise SystemExit("runner=docker, but Docker does not answer (`docker info`): start Docker, or use runner=process")
    if have_docker:
        subprocess.run(["docker", "build", "-q", "-f", DOCKERFILE, "-t", IMAGE, "."], cwd=REPO, check=True,
                       stdout=subprocess.DEVNULL)                                       # cached after the first time
        command, name = docker_command(model_dir, out_dir, **settings), "docker"
    else:
        command, name = process_command(model_dir, out_dir, **settings), "process"

    code = subprocess.run(command, cwd=REPO).returncode
    if code == MEMORY_KILLED and have_docker:
        return {"runner": name, "passed": False, "limits_enforced": True, "warnings": [],
                "violations": [f"killed for memory: above {settings['memory_limit_gib']:g} GiB"]}
    if code != 0:
        raise SystemExit(f"the serve check ({name}) exited with code {code}")
    return json.loads(result_file.read_text()) | {"runner": name}


# ---------------------------------------------------------------------------------------------------------------------
# By hand
# ---------------------------------------------------------------------------------------------------------------------

def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", required=True, help="folder with the .onnx files (and their .onnx.json info files)")
    ap.add_argument("--runner", choices=RUNNERS, default="auto")
    ap.add_argument("--out", default=None, help="write the result json here")
    ap.add_argument("--mode", choices=["gate", "diagnostic"], default="gate", help="gate = exit code 2 on a violation")
    # the defaults are those of conf/serve/default.yaml (tests/test_serve_runner.py keeps them equal)
    ap.add_argument("--tiles", type=int, default=1)
    ap.add_argument("--size", type=int, default=1280)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--intra", type=int, default=2)
    ap.add_argument("--cpu-limit", type=float, default=4.0)
    ap.add_argument("--memory-limit-gib", type=float, default=16.0)
    ap.add_argument("--memory-margin-gib", type=float, default=2.0)
    ap.add_argument("--max-request-s", type=float, default=None)
    return ap


def main():
    a = parser().parse_args()
    with tempfile.TemporaryDirectory(prefix="serve_runner_") as work:
        res = run(Path(a.models), Path(work), a.runner, tiles=a.tiles, size=a.size, repeats=a.repeats, workers=a.workers,
                  intra=a.intra, cpu_limit=a.cpu_limit, memory_limit_gib=a.memory_limit_gib,
                  memory_margin_gib=a.memory_margin_gib, max_request_s=a.max_request_s)
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))
    if res["violations"] and a.mode == "gate":
        print(f"SERVE GATE FAILED ({res['runner']}): {'; '.join(res['violations'])}")
        raise SystemExit(GATE_FAILED_EXIT_CODE)


if __name__ == "__main__":
    main()
