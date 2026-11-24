"""Lesson 7: chain two runs.   python docs/learn_clearml/lesson_7_pipeline.py [road_share]   (0.07 passes, 0.005 fails)"""
import sys

from clearml import PipelineController, Task


def base(name: str, script: str) -> str:
    """Register a base task from a script (in your project: python -m src.gates.<gate>, once)."""
    return Task.create(project_name="learn-clearml", task_name=name, script=script, force_single_script_file=True,
                       add_task_init_call=False, packages=["clearml"]).id


share = sys.argv[1] if len(sys.argv) > 1 else "0.07"
pipe = PipelineController(name="lesson 7 pipeline", project="learn-clearml", version="1.0.0")
pipe.add_step(name="gate", base_task_id=base("lesson 7: gate base", "docs/learn_clearml/lesson_7_gate.py"),
              execution_queue="learn", parameter_override={"Settings/road_share": share})
pipe.add_step(name="train", parents=["gate"],
              base_task_id=base("lesson 7: train base", "docs/learn_clearml/lesson_7_train.py"),
              execution_queue="learn")
pipe.start_locally()                 # the controller runs here; each step is cloned and sent to the queue "learn"
print("pipeline done")
