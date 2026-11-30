#!/usr/bin/env bash
# Download the 17 (of 19) packages the ADI scan blocked that we need (30 Nov 2026) as wheel files for the
# on-prem machine (Linux x86_64, Python 3.12, CUDA), to bring in on-prem by hand.
# Versions come from requirements.linux-cuda.lock.txt. --no-deps: everything else
# (including the NVIDIA CUDA wheels, which were only warned) comes in through ADI.
#
# Usage: tools/download_blocked_wheels.sh [out_dir]   (default: blocked_wheels/)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-blocked_wheels}"
LOCK=requirements.linux-cuda.lock.txt
# onnx-ir and onnxscript were also blocked but are not needed: they are only for torch's dynamo
# ONNX exporter, and src/export_onnx.py uses dynamo=False (checked: export works without them).
BLOCKED=(torch torchvision pandas sqlalchemy onnx pytorch-lightning lightning
         alembic geopandas kornia lightly onnx-graphsurgeon
         optuna segmentation-models-pytorch timm torchgeo torchmetrics)

mkdir -p "$OUT"
for pkg in "${BLOCKED[@]}"; do
  pin=$(grep -iE "^${pkg}==" "$LOCK") || { echo "not in $LOCK: $pkg" >&2; exit 1; }
  echo "== $pin"
  .venv/bin/python -m pip download "$pin" --no-deps --only-binary=:all: -d "$OUT" \
    --python-version 3.12 --implementation cp --abi cp312 \
    --platform manylinux_2_28_x86_64 --platform manylinux2014_x86_64 --platform manylinux_2_17_x86_64
done
(cd "$OUT" && shasum -a 256 *.whl > SHA256SUMS)
echo "Done: $(ls "$OUT"/*.whl | wc -l | tr -d ' ') wheels in $OUT/ (checksums in $OUT/SHA256SUMS)"
