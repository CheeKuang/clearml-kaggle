"""Score exported ONNX models on the same 120 val crops at the server's own scale (native), each at its own info-file threshold.

  python tools/compare_onnx.py <class> <data config> name=task:<ClearML task id> name=file:<path to .onnx> ...
A "task:" model is the onnx_shrunk + onnx_meta artifacts of that training task; a "file:" model needs its <file>.json info file next to it."""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
from clearml import Task  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.tiles import TileDataset  # noqa: E402
from src.export_onnx import validate_onnx  # noqa: E402

cls, data = sys.argv[1], sys.argv[2]
with initialize_config_dir(config_dir=str(ROOT / "conf"), version_base=None):
    cfg = compose("config", overrides=[f"data={data}", "clearml.enabled=false"])
ds = TileDataset(ROOT / "data/oem_416", cfg.data.splits.val, cfg, limit=120, seed=0)
for arg in sys.argv[3:]:
    name, spec = arg.split("=", 1)
    kind, ref = spec.split(":", 1)
    if kind == "task":
        t = Task.get_task(task_id=ref)
        f = Path(t.artifacts["onnx_shrunk"].get_local_copy())
        thr = json.loads(Path(t.artifacts["onnx_meta"].get_local_copy()).read_text())["threshold"]
    else:
        f = Path(ref)
        thr = json.loads(Path(str(f) + ".json").read_text())["threshold"]
    r = validate_onnx({"onnx": f}, ds, thr, 1280, scale="native")
    print("RESULT", cls, name, "thr", thr, {k.replace("onnx_", ""): round(v, 4) for k, v in r.items()}, flush=True)
