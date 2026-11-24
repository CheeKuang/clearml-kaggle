"""Lesson 10: every Hydra / OmegaConf call in YOUR code, by lesson.   python docs/learn_hydra/lesson_10_map.py"""
import re
from pathlib import Path

LESSONS = [
    (r"OmegaConf\.(create|load)\(", 1, "make a config object"),
    (r"register_new_resolver", 2, "custom ${...} resolver"),
    (r"OmegaConf\.merge\(|set_struct", 3, "merge / struct"),
    (r"OmegaConf\.(to_container|select|is_config|save|to_yaml)\(", 4, "get values out"),
    (r"@hydra\.main|HydraConfig\.get\(", 5, "the Hydra app"),
    (r"compose\(|initialize_config_dir", 8, "compose without the decorator"),
    (r"instantiate\(", 9, "_target_ -> object"),
]
for f in sorted(Path("src").rglob("*.py")):
    in_doc = False
    for n, line in enumerate(f.read_text().splitlines(), 1):
        q = line.count('"""')
        was, in_doc = in_doc, in_doc ^ (q % 2 == 1)
        if was or q:
            continue
        code = line.split("#")[0]
        for pattern, lesson, what in LESSONS:
            if re.search(pattern, code):
                print(f"lesson {lesson:<2} {str(f) + ':' + str(n):38} {what:30} {code.strip()[:60]}")
                break
