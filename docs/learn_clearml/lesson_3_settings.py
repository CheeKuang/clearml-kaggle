"""Lesson 3: settings ClearML can change.   python docs/learn_clearml/lesson_3_settings.py"""
from clearml import Task

task = Task.init(project_name="learn-clearml", task_name="lesson 3: settings")
settings = {"epochs": 5, "lr": 0.0003, "data": "oem_road"}
settings = task.connect(settings, name="Settings")     # here: records them. On an agent: returns the edited values
print("running with", settings)
print("task id:", task.id)
