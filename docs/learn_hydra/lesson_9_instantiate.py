"""Lesson 9: _target_ and instantiate: a config becomes an object.   python docs/learn_hydra/lesson_9_instantiate.py"""
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("len", lambda x: len(x) if x else 1, replace=True)
with initialize_config_dir(config_dir=str(Path(__file__).resolve().parent / "conf"), version_base="1.3"):
    cfg = compose("config")

print(OmegaConf.to_yaml(cfg.model, resolve=True))
model = instantiate(cfg.model)            # = torch.nn.Conv2d(in_channels=3, out_channels=1, kernel_size=3, padding=1)
print(model)
print("output:", tuple(model(torch.rand(1, 3, 8, 8)).shape))

with initialize_config_dir(config_dir=str(Path(__file__).resolve().parent / "conf"), version_base="1.3"):
    two = compose("config", overrides=["+data.classes.building=[8]"])          # one more class
print("two classes ->", instantiate(two.model))
