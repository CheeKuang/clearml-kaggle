"""Lesson 7 step 1, a gate: exit code 2 when road is too rare. Run by the pipeline, not by you."""
import sys

from clearml import Task

task = Task.init(project_name="learn-clearml", task_name="lesson 7: gate")
s = task.connect({"road_share": 0.07, "min_share": 0.01}, name="Settings")
share, need = float(s["road_share"]), float(s["min_share"])
print(f"road covers {share:.1%} of the pixels, the gate needs at least {need:.1%}")
if share < need:
    print("GATE FAILED")
    sys.exit(2)                                          # non-zero: ClearML marks the step failed
print("gate passed")
