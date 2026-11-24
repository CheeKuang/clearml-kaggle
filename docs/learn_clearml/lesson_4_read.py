"""Lesson 4b: fetch a run's files from another script.   python docs/learn_clearml/lesson_4_read.py <task id>"""
import sys

from clearml import Task

task = Task.get_task(task_id=sys.argv[1])
print("artifacts:", list(task.artifacts))
path = task.artifacts["onnx_meta"].get_local_copy()       # downloads into the local cache, returns the path
print("downloaded to:", path)
print("content:", open(path).read())
print("summary:", task.artifacts["summary"].get())        # .get() turns it back into a Python object
