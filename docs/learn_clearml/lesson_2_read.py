"""Lesson 2b: read the numbers back from the server.   python docs/learn_clearml/lesson_2_read.py <task id>"""
import sys

from clearml import Task

task = Task.get_task(task_id=sys.argv[1])
curve = task.get_reported_scalars()["val"]["iou"]          # {"x": iterations, "y": values}
print("val/iou x:", curve["x"])
print("val/iou y:", curve["y"])
print("last values:", task.get_last_scalar_metrics()["val"]["iou"])
