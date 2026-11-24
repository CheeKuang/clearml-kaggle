"""Lesson 4: attach files to a run.   python docs/learn_clearml/lesson_4_files.py"""
import json
import tempfile
from pathlib import Path

from clearml import Task

task = Task.init(project_name="learn-clearml", task_name="lesson 4: files")
sidecar = Path(tempfile.mkdtemp()) / "road.onnx.json"            # a stand-in for the real pipeline's sidecar
sidecar.write_text(json.dumps({"classes": ["road"], "threshold": 0.55}))

task.upload_artifact("onnx_meta", artifact_object=str(sidecar))           # a file: uploaded as it is
task.upload_artifact("summary", artifact_object={"best_val_iou": 0.62})   # a dict: stored as JSON
print("task id:", task.id)
task.close()                                                              # waits until the uploads are done
