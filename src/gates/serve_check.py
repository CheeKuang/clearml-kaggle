"""python -m src.gates.serve_check --models models [--tiles 4] [--memory-limit-gib 16] [--memory-margin-gib 2] [--max-request-s 30]

This file MEASURES. Where it runs (inside Docker with the limits enforced, or in a fresh process) is chosen by
src/gates/serve_runner.py, which starts this same command either way.

Resource check of the PRODUCTION inference path: every .onnx in --models is loaded into ONE process, as the Chisel
server does, and requests of --tiles tiles of 1280 x 1280 run through the same pattern:
  * onnxruntime CPU sessions with the server's options (2 intra-op threads, 1 inter-op, memory arena off)
  * a thread pool of --workers (server default 2), one lock per model, at most max(2*workers, n_models) jobs in flight
  * per tile and model: preprocess (RGB/255, CHW) -> session.run -> serving/postprocess_semantic.py
It reports latency, peak memory and the average number of busy CPU cores, and fails (exit code 2) when the peak memory is
ABOVE memory_limit_gib - memory_margin_gib (inclusive: exactly equal passes) or the request is slower than max_request_s.
The limits are those of the production pod "Chisel Model": memory request 16 GiB (limit 32), CPU request 4 (limit 8). The
margin covers what this check leaves out (image decoding, full-size masks, the web server). The peak is exact in any process,
but only a container that enforces the limits (docker --cpus/--memory, a k8s pod) also KILLS a model set that is too big.
Not covered: image decoding, alpha masking, winner-take-all, colouring and PNG encoding of the real server.

cover if the model is able to run on chisel server with the specified resource limits and request patterns. before and after training

Words used below:
  request     one call to the server: --tiles tiles, each run through EVERY model (the server's 4 classes)
  in flight   jobs submitted to the thread pool and not finished yet (the server caps them)
  peak RSS    the most memory this process held at once (resident set size), in GiB
  p95         the 95th percentile: 95 % of the requests were at least this fast
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from serving.postprocess_semantic import postprocess_semantic_masks

from ..common.envinfo import cgroup_limits, peak_rss_gib

DEFAULT_THRESHOLD = 0.5                      # when a model has no info-file threshold
GATE_FAILED_EXIT_CODE = 2


class Model:
    """One ONNX file loaded the way the Chisel server loads it (server.py, ONNXModel), with its info-file threshold.
    `seconds` collects how long each run took."""

    def __init__(self, path: Path, intra: int):
        options = ort.SessionOptions()
        options.enable_mem_pattern, options.enable_cpu_mem_arena = True, False   # as in the server: memory goes back at once
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads, options.inter_op_num_threads = intra, 1
        self.name = path.stem
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.outputs = [x.name for x in self.session.get_outputs()]
        info_path = path.with_suffix(".onnx.json")
        threshold = json.loads(info_path.read_text()).get("threshold") if info_path.exists() else None
        self.threshold = threshold or DEFAULT_THRESHOLD
        self.lock, self.seconds = threading.Lock(), []

    def predict(self, tensor: np.ndarray, size: int):
        """One tile through the model, then the server's post-processing: a 0/255 mask of size x size."""
        with self.lock:                                                 # one run at a time per model, like the server
            start = time.perf_counter()
            outputs = self.session.run(self.outputs, {self.input: tensor})
            self.seconds.append(time.perf_counter() - start)
        return postprocess_semantic_masks(outputs, (size, size), 1.0, (0.0, 0.0), size, self.threshold)


def request(models, tiles: int, size: int, pool, max_inflight: int) -> float:
    """One request = `tiles` tiles x every model, submitted with the server's in-flight limit."""
    rng = np.random.default_rng(0)
    start, inflight = time.perf_counter(), set()
    for _ in range(tiles):
        tile = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)                       # BGR like cv2
        # BGR -> RGB, /255, HWC -> (1, C, H, W): the server's preprocess for a full 1280 tile
        tensor = np.ascontiguousarray(tile[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
        for model in models:
            inflight.add(pool.submit(model.predict, tensor, size))
            if len(inflight) >= max_inflight:                    # wait for one to finish before adding more
                done, inflight = cf.wait(inflight, return_when=cf.FIRST_COMPLETED)
                for job in done:
                    job.result()
    for job in cf.as_completed(inflight):
        job.result()
    return time.perf_counter() - start


def measure(files: list[Path], tiles: int = 1, size: int = 1280, repeats: int = 3, workers: int = 2,
            intra: int = 2) -> dict:
    """Load every model into this process, run one warm-up request, then `repeats` timed requests.
    Returns timings, peak memory, busy CPU cores and the container's limits (cgroup), if any."""
    models = [Model(f, intra) for f in files]
    print(f"[serve] loaded {[m.name for m in models]}; peak RSS after load {peak_rss_gib():.2f} GiB", flush=True)
    limit = max(workers * 2, len(models))
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        request(models, 1, size, pool, limit)                                               # warm-up
        for m in models:
            m.seconds.clear()
        walls, cpu_start, wall_start = [], time.process_time(), time.perf_counter()
        for i in range(repeats):
            walls.append(request(models, tiles, size, pool, limit))
            print(f"[serve] request {i + 1}/{repeats} ({tiles} tile(s) x {len(models)} models): {walls[-1]:.2f}s",
                  flush=True)
        # CPU seconds used per wall second = how many cores were busy on average
        busy = (time.process_time() - cpu_start) / (time.perf_counter() - wall_start)
    cg_cpu, cg_mem = cgroup_limits()
    return {"models": [m.name for m in models], "tiles_per_request": tiles, "size": size,
            "request_mean_s": float(np.mean(walls)), "request_p95_s": float(np.percentile(walls, 95)),
            "per_model_mean_s": {m.name: float(np.mean(m.seconds)) for m in models},
            "peak_rss_gib": peak_rss_gib(), "cpu_cores_busy": busy,
            "threads_in_use": min(workers, len(models)) * intra,
            "cgroup_cpus": cg_cpu, "cgroup_mem_gib": cg_mem, "host_cpus": os.cpu_count()}


def evaluate(res: dict, cpu_limit: float, memory_limit_gib: float, memory_margin_gib: float,
             max_request_s: float | None) -> dict:
    """Add `violations`, `warnings` and `passed` to a measure() result. A limit is broken only when the value is
    ABOVE it (equal passes). The memory budget is the pod's memory request minus the margin. Missing container limits
    are warnings, not violations."""
    warnings, violations = [], []
    budget = memory_limit_gib - memory_margin_gib
    if res["cgroup_cpus"] is None:
        warnings.append("no CPU cgroup limit detected: not inside the production envelope")
    elif res["cgroup_cpus"] < cpu_limit:
        warnings.append(f"container limited to {res['cgroup_cpus']:.1f} CPUs < cpu_limit {cpu_limit}")
    if res["cgroup_mem_gib"] is None:
        warnings.append("no memory cgroup limit detected: peak RSS is measured, the limit is not enforced")
    if res["peak_rss_gib"] > budget:
        violations.append(f"peak_rss {res['peak_rss_gib']:.2f} GiB > {budget:g} GiB "
                          f"({memory_limit_gib:g} GiB memory request - {memory_margin_gib:g} GiB margin)")
    if max_request_s is not None and res["request_p95_s"] > max_request_s:
        violations.append(f"request p95 {res['request_p95_s']:.2f}s > {max_request_s}s "
                          f"for {res['tiles_per_request']} tile(s)")
    # a pass without enforced limits (a Mac, a Kaggle notebook) is a rough guide, not the verdict: say so in the result
    limits_enforced = res["cgroup_cpus"] is not None and res["cgroup_mem_gib"] is not None
    return {**res, "passed": not violations, "limits_enforced": limits_enforced, "memory_budget_gib": budget,
            "violations": violations, "warnings": warnings}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models", help="folder with the .onnx files (or a single file)")
    ap.add_argument("--tiles", type=int, default=1, help="1280x1280 tiles per request")
    ap.add_argument("--size", type=int, default=1280)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2, help="server THREAD_POOL_SIZE")
    ap.add_argument("--intra", type=int, default=2, help="onnxruntime threads per model (server: 2)")
    # the defaults are those of conf/serve/default.yaml (tests/test_serve_runner.py keeps them equal)
    ap.add_argument("--cpu-limit", type=float, default=4.0, help="the pod's CPU request")
    ap.add_argument("--memory-limit-gib", type=float, default=16.0, help="the pod's memory request")
    ap.add_argument("--memory-margin-gib", type=float, default=2.0, help="kept free for what this check does not model")
    ap.add_argument("--max-request-s", type=float, default=None)
    ap.add_argument("--mode", choices=["gate", "diagnostic"], default="gate")
    ap.add_argument("--out", default=None, help="write the result json here")
    return ap


def main():
    a = parser().parse_args()

    models_path = Path(a.models)
    if not (files := sorted(models_path.glob("*.onnx")) if models_path.is_dir() else [models_path]):
        raise SystemExit(f"no .onnx files in {models_path}")
    res = evaluate(measure(files, a.tiles, a.size, a.repeats, a.workers, a.intra),
                   a.cpu_limit, a.memory_limit_gib, a.memory_margin_gib, a.max_request_s)
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))
    if res["violations"] and a.mode == "gate":
        print(f"SERVE GATE FAILED: {'; '.join(res['violations'])}")
        raise SystemExit(GATE_FAILED_EXIT_CODE)


if __name__ == "__main__":
    main()
