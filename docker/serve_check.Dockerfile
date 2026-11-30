# The Chisel server mock-up: src/gates/serve_check.py inside a container that ENFORCES the production limits.
#   build:  docker build -f docker/serve_check.Dockerfile -t chisel-serve-check .
#   run:    sh docker/serve_check.sh <folder with the .onnx files>
# Library versions are the ones in the server's poetry.lock (lectern-models/Chisel), not the ones of this repo's .venv:
# onnxruntime's memory use can change between versions. Only what serve_check imports is copied in (no torch, no ClearML).
FROM python:3.12-slim

# libgomp1: onnxruntime's OpenMP runtime (the server image installs it too)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir onnxruntime==1.28.0 numpy==2.5.1 opencv-python-headless==4.13.0.92 omegaconf

WORKDIR /app
COPY src/__init__.py src/__init__.py
COPY src/common/__init__.py src/common/envinfo.py src/common/
COPY src/gates/__init__.py src/gates/serve_check.py src/gates/
COPY serving/__init__.py serving/postprocess_semantic.py serving/

ENTRYPOINT ["python", "-m", "src.gates.serve_check"]
