"""Lesson 4: getting values out: to_container, select, is_config, save/load.   python docs/learn_hydra/lesson_4_getting_out.py"""
import tempfile
from pathlib import Path

from omegaconf import OmegaConf

OmegaConf.register_new_resolver("len", lambda x: len(x) if x else 1, replace=True)
cfg = OmegaConf.create({"data": {"classes": {"road": [4]}}, "model": {"in_channels": 3, "out_channels": "${len:${data.classes}}"},
                        "loss": {"pos_weight": None}})

plain = OmegaConf.to_container(cfg, resolve=True)                 # plain dicts and lists, ${...} worked out
print(type(plain).__name__, plain)

print(OmegaConf.select(cfg, "model.out_channels"),               # a dotted path as a string
      OmegaConf.select(cfg, "model.nope"),                        # missing -> None, no error
      OmegaConf.select(cfg, "model.nope", default="-"))
print(OmegaConf.is_config(OmegaConf.select(cfg, "data")),         # a block of keys?
      OmegaConf.is_config(OmegaConf.select(cfg, "model.in_channels")))   # or one value?

path = Path(tempfile.mkdtemp()) / "config.yaml"
OmegaConf.save(cfg, path, resolve=True)                           # what train.py does for run_config/
print(path.read_text())
print("loaded back equal:", OmegaConf.load(path) == OmegaConf.create(plain))
