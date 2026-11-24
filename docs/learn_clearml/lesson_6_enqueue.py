"""Lesson 6b: base task -> clone -> queue.   python docs/learn_clearml/lesson_6_enqueue.py"""
from clearml import Task

base = Task.create(project_name="learn-clearml", task_name="lesson 6: base",
                   script="docs/learn_clearml/lesson_6_job.py",
                   force_single_script_file=True,     # store the script itself: no git needed (it is not committed)
                   add_task_init_call=False,          # the script already calls Task.init
                   packages=["clearml"])
print("base task:", base.id, "status:", base.status)

clone = Task.clone(source_task=base, name="lesson 6: clone, 2 epochs")
clone.set_parameter("Settings/epochs", 2)
Task.enqueue(clone, queue_name="learn")
print("enqueued:", clone.id, "-> queue 'learn'")
