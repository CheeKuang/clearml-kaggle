#!/bin/sh
# The Chisel server mock-up with the production limits ENFORCED (pod "Chisel Model": CPU request 4, memory request 16 GiB):
#   sh docker/serve_check.sh <folder with the .onnx files> [extra flags, e.g. --tiles 2 --out result.json --runner process]
# It only starts src/gates/serve_runner.py (standard library only, so no onnxruntime is needed on this machine).
# The limits and the 2 GiB margin are the defaults of that command, the same as conf/serve/default.yaml.
set -eu
[ $# -ge 1 ] || { echo "usage: sh docker/serve_check.sh <models folder> [serve_runner flags]" >&2; exit 1; }
models=$1; shift
exec python3 "$(dirname "$0")/../src/gates/serve_runner.py" --runner docker --models "$models" "$@"
