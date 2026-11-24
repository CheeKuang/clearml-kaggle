"""Lesson 5b: use a dataset by id.   python docs/learn_clearml/lesson_5_read.py <dataset id>"""
import sys

from clearml import Dataset

ds = Dataset.get(dataset_id=sys.argv[1])
print("files:", sorted(ds.list_files()))                 # from the dataset's record: nothing downloaded yet
folder = ds.get_local_copy()                             # downloads once, then reuses the cache
print("local copy:", folder)
ds.add_files(path=folder)                                # try to change a finalized dataset: the SERVER refuses
print("still the same files:", len(Dataset.get(dataset_id=sys.argv[1]).list_files()))
