"""Lesson 7 step 2, the "training": runs only if the gate passed. Run by the pipeline, not by you."""
from clearml import Task

task = Task.init(project_name="learn-clearml", task_name="lesson 7: train")
s = task.connect({"epochs": 2}, name="Settings")
for epoch in range(int(s["epochs"])):
    print("training epoch", epoch)
