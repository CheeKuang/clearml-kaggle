"""Collect the model files of the five variations into one folder each (a model server's MODELS_DIRECTORY):

  yolo_old      the original production YOLO models (~/Desktop/chisel_yolo_backup)
  A_unet        Unet / ResNet-34 trained normally (vegetation: trees only)
  B_freeze8     Unet / ResNet-34, encoder frozen to epoch 8, then unfrozen (experiment 2)
  C_segformer   SegFormer b0
  best_mix      road + building from A, water + vegetation from B
Each model = the onnx_shrunk file and its info file of the ClearML training task. Usage: python tools/build_variant_folders.py <out dir>"""
import json
import shutil
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
from clearml import Task  # noqa: E402
from clearml.backend_api.session.client import APIClient  # noqa: E402

OUT = Path(sys.argv[1]); SCR = Path("/private/tmp/claude-502/-Users-khoocheekuang-Desktop-chisel-pipeline-new/64fa6d72-5498-439d-8cc0-ae6f4bf90b80/scratchpad")
api = APIClient()
def find(cls, prefix): return [x for x in api.tasks.get_all(name=f"^train_{cls}$", only_fields=["id"], page_size=200) if x.id.startswith(prefix)][0].id
A = {"road": find("road", "79c4c7c5"), "building": find("building", "b0fb3ae8"), "water": find("water", "1a8d5675"), "vegetation": "66b138f0e5c1414b9798143183d320b4"}
B = json.load(open(SCR / "freeze_exp2.json"))
C = {"road": "ec4740d5021249a6aee31604571de865", "building": "5a59a2c0f84444bfb951f1e068dbf498", "water": "27cf6384bc80480898f885cfe2d49877", "vegetation": "a5c34db1aaf543c0a936a98eb8506cc1"}
MIX = {"road": ("A", A), "building": ("A", A), "water": ("B", B), "vegetation": ("B", B)}

def put(folder, cls, task_id):
    t = Task.get_task(task_id=task_id); d = OUT / folder; d.mkdir(parents=True, exist_ok=True)
    shutil.copy(t.artifacts["onnx_shrunk"].get_local_copy(), d / f"{cls}.onnx"); shutil.copy(t.artifacts["onnx_meta"].get_local_copy(), d / f"{cls}.onnx.json")
    meta = json.loads((d / f"{cls}.onnx.json").read_text()); print(f"{folder:12} {cls:11} {meta['architecture']:18} threshold {meta['threshold']}  task {task_id[:8]}", flush=True)

d = OUT / "yolo_old"; d.mkdir(parents=True, exist_ok=True)
for f in Path.home().joinpath("Desktop/chisel_yolo_backup").glob("*.onnx"): shutil.copy(f, d / f.name)
print("yolo_old     ", sorted(p.name for p in d.iterdir()))
for cls in ("road", "building", "water", "vegetation"):
    put("A_unet", cls, A[cls]); put("B_freeze8", cls, B[cls]); put("C_segformer", cls, C[cls]); put("best_mix", cls, MIX[cls][1][cls])
