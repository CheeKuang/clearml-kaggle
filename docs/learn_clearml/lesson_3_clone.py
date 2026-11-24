"""Lesson 3b: clone a run and edit one setting.   python docs/learn_clearml/lesson_3_clone.py <task id>"""
import sys

from clearml import Task

base = Task.get_task(task_id=sys.argv[1])
clone = Task.clone(source_task=base, name="lesson 3: clone, 2 epochs")    # a new Task, status "created" (draft)
clone.set_parameter("Settings/epochs", 2)                                 # <section>/<key>, as in the web page
print("clone id:", clone.id, "status:", clone.status)
print("base  epochs:", base.get_parameter("Settings/epochs"))
print("clone epochs:", clone.get_parameter("Settings/epochs"))
