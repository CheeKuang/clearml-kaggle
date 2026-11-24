"""Lesson 5: a versioned dataset.   python docs/learn_clearml/lesson_5_dataset.py"""
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from clearml import Dataset

root = Path(tempfile.mkdtemp()) / "mini_road"            # the same layout as data/oem_416, three tiny crops
for split, names in (("train", ["aachen_10_0_0", "aachen_10_0_417"]), ("val", ["vienna_3_0_0"])):
    for sub in ("images", "masks"):
        (root / split / sub).mkdir(parents=True)
    for n in names:
        Image.fromarray(np.full((8, 8, 3), 120, np.uint8)).save(root / split / "images" / f"{n}.png")
        Image.fromarray(np.full((8, 8), 4, np.uint8)).save(root / split / "masks" / f"{n}.png")   # all road (id 4)

ds = Dataset.create(dataset_project="learn-clearml", dataset_name="mini-road")
ds.add_files(path=str(root))
ds.upload()
ds.finalize()                                           # read-only from now on
print("dataset id:", ds.id)
