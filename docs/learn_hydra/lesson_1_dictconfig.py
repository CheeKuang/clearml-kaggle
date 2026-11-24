"""Lesson 1: the config object.   python docs/learn_hydra/lesson_1_dictconfig.py"""
from omegaconf import OmegaConf

cfg = OmegaConf.create({"train": {"epochs": 30, "batch_size": 8}, "data": {"classes": {"road": [4]}}})
print(type(cfg).__name__)                                          # not a dict
print(cfg.train.epochs, cfg["train"]["batch_size"], cfg.data.classes.road)   # dots or brackets
cfg.train.epochs = 5                                               # change a value
print(OmegaConf.to_yaml(cfg))
try:
    print(cfg.train.lr)                                            # a key that is not there
except Exception as e:
    print(type(e).__name__ + ":", str(e).splitlines()[0])

road = OmegaConf.load("docs/learn_hydra/conf/loss/road.yaml")     # a YAML file, read by OmegaConf alone
print(OmegaConf.to_yaml(road))
