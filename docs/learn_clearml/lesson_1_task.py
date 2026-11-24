"""Lesson 1: record one run.   python docs/learn_clearml/lesson_1_task.py"""
from clearml import Task

task = Task.init(project_name="learn-clearml", task_name="lesson 1: road run")   # creates the record on the server

print("pretending to train a road model...")
print("task id:", task.id)
print("web page:", task.get_output_log_web_page())
