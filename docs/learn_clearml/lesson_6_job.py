"""Lesson 6: the script an AGENT runs. Do not run it yourself: lesson_6_enqueue.py puts it in the queue."""
import sys

from clearml import Task

task = Task.init(project_name="learn-clearml", task_name="lesson 6: job")
settings = task.connect({"epochs": 5}, name="Settings")
print("running locally?", Task.running_locally())        # False when an agent runs it
print("python:", sys.executable)
for epoch in range(int(settings["epochs"])):
    print("epoch", epoch)
