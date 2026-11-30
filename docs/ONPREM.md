# Bringing the pipeline on-prem (offline GPU machine)

Target: Linux x86_64, Python 3.12, NVIDIA GPU with CUDA 13 (driver 580 or newer: check with `nvidia-smi`).
Status on 30 Nov 2026: the ADI scan blocked 19 packages. Everything else comes in through ADI.

## What to bring in

| # | What | Where it is | Size | How it comes in |
|---|------|-------------|------|-----------------|
| 1 | Pinned package list | `requirements.linux-cuda.lock.txt` | small | Send to ADI; they import everything in it except item 2 |
| 2 | 17 blocked wheels + `SHA256SUMS` | `blocked_wheels/` (make with `tools/download_blocked_wheels.sh`) | ~580 MB | On-prem by hand |
| 3 | Pipeline code | `git bundle create chisel.bundle --all` | small | On-prem by hand |
| 4 | Encoder weights (smp, ImageNet) | `weights/*.pth`: resnet34, resnet50, mit_b0, mit_b1, mit_b2 | ~340 MB | On-prem by hand, to `./weights` (or `CHISEL_WEIGHTS`) |
| 5 | torchgeo weights | `~/.cache/torch/hub/checkpoints/resnet50_sentinel2_all_moco-df8b932e.pth` | ~95 MB | Copy to the same folder on the GPU machine |
| 6 | Datasets | `data/` (see below) | GBs | On-prem by hand, to `CHISEL_DATA` |

The 17 wheels: torch 2.14.1, torchvision 0.29.1, pandas 3.1.0, sqlalchemy 2.1.6, onnx 1.18.0, lightning 2.6.6,
pytorch-lightning 2.6.6, alembic 1.20.1, geopandas 1.2.0, kornia 0.9.0, lightly 1.6.0, onnx-graphsurgeon 0.6.1,
optuna 5.0.0, segmentation-models-pytorch 0.6.0, timm 1.0.30, torchgeo 0.10.1, torchmetrics 1.9.0.

onnx-ir and onnxscript were also blocked but are not needed: they are only for torch's dynamo ONNX exporter,
and `src/export_onnx.py` uses `dynamo=False`.

The 15 NVIDIA CUDA wheels (nvidia-cublas, nvidia-cudnn-cu13, ...) were only warned (licence). Training needs them.
If ADI does not bring them in, download them too: same `pip download` flags as the script, versions from the lock file.

Datasets (bring only the ones you train on; the `.zip` files duplicate the folders):
`data/OpenEarthMap_wo_xBD` (14 GB), `data/oem_416` (3 GB), `data/loveda*` (2.3 GB each), `data/singapore_raw` (375 MB).
ClearML Datasets: copy each one's `get_local_copy()` folder to `<CHISEL_DATA>/<dataset id>/`.

## Installing on the GPU machine

```bash
python3.12 -m venv .venv && source .venv/bin/activate
sha256sum -c blocked_wheels/SHA256SUMS --ignore-missing   # in blocked_wheels/
pip install --find-links blocked_wheels -r requirements.linux-cuda.lock.txt   # ADI index for the rest
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # want: 2.14.1 True
```

## Running offline

```bash
export CHISEL_OFFLINE=1        # or =record to keep a ClearML zip for tools/import_offline.py
export CHISEL_DATA=/path/to/data
export CHISEL_WEIGHTS=./weights
```

See `src/common/offline.py` for what offline mode changes.
