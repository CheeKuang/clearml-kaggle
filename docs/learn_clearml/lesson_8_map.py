"""Lesson 8: find every ClearML call in YOUR code and name the lesson it comes from.   python docs/learn_clearml/lesson_8_map.py"""
import re
from pathlib import Path

LESSONS = [                                   # (pattern in the code, lesson number, what it is)
    (r"Task\.init\(", 1, "record a run"),
    (r"execute_remotely\(", 6, "send this run to a queue"),
    (r"report_scalar\(|report_single_value\(|report_image\(|report_table\(|report_histogram\(|get_logger\(", 2, "send numbers / pictures"),
    (r"\.connect\(|connect_configuration\(|update_parameters\(", 3, "settings"),
    (r"upload_artifact\(|\.artifacts\[|StorageManager", 4, "files"),
    (r"ClearMLDataset\.get\(|Dataset\.create\(|Dataset\.get\(|list_files\(", 5, "data"),
    (r"PipelineController\(|add_step\(|mark_failed\(|sys\.exit\(2\)|Task\.get_tasks\(", 7, "pipelines and gates"),
]
FILES = ["src/common/clearml_utils.py", "src/training/train.py", "src/training/logger.py", "src/data/tiles.py",
         "src/data/upload.py", "src/data/scenes.py", "src/orchestration/pipeline.py", "src/gates/serve_gate.py"]

for f in FILES:
    in_doc = False
    for n, line in enumerate(Path(f).read_text().splitlines(), 1):
        quotes = line.count('"""')
        was_doc, in_doc = in_doc, in_doc ^ (quotes % 2 == 1)
        if was_doc or quotes:                       # docstring text describes the code, it is not a call
            continue
        code = line.split("#")[0]
        for pattern, lesson, what in LESSONS:
            if re.search(pattern, code):
                print(f"lesson {lesson}  {f}:{n:<4} {what:24} {code.strip()[:70]}")
                break
