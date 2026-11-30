#!/bin/sh
# The Chisel server mock-up with the production limits ENFORCED (4 request / 8 limit vCPU, 8 GiB):
#   sh docker/serve_check.sh <folder with the .onnx files> [extra serve_check flags, e.g. --tiles 2]
# Env: CPUS (default 8), MEM (default 8g), OUT (default: serve_check_docker.json next to this repo's root).
set -eu
cd "$(dirname "$0")/.."
[ $# -ge 1 ] || { echo "usage: sh docker/serve_check.sh <models folder> [serve_check flags]" >&2; exit 1; }
models=$(cd "$1" && pwd); shift
cpus=${CPUS:-8}; mem=${MEM:-8g}
docker build -q -f docker/serve_check.Dockerfile -t chisel-serve-check . >/dev/null
# --memory-swap = --memory: no swap, so the container cannot get past the limit by spilling to disk
docker run --rm --cpus "$cpus" --memory "$mem" --memory-swap "$mem" \
  -v "$models":/models:ro -v "$PWD":/out \
  chisel-serve-check --models /models --cpu-limit "$cpus" --out /out/${OUT:-serve_check_docker.json} "$@"
