"""Lesson 0: can this machine talk to the ClearML server?   python docs/learn_clearml/lesson_0_check.py"""
from clearml import Task

projects = Task.get_projects()                     # one API call, with the keys in ~/clearml.conf
print(len(projects), "projects on the server, e.g.", sorted(p.name for p in projects)[:3])
