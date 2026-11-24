"""Lesson 2: ${...} interpolation and a custom resolver.   python docs/learn_hydra/lesson_2_interpolation.py"""
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("len", lambda x: len(x) if x else 1, replace=True)   # as in src/__init__.py:4

cfg = OmegaConf.create("""
data:
  name: road
  in_channels: 3
  classes: {road: [4]}
model:
  in_channels: ${data.in_channels}
  out_channels: ${len:${data.classes}}
task_name: ${data.name}-run
""")
print(cfg.model.in_channels, cfg.model.out_channels, cfg.task_name)
print(OmegaConf.to_yaml(cfg.model))                     # stored as text
print(OmegaConf.to_yaml(cfg.model, resolve=True))       # resolved

cfg.data.classes = {"road": [4], "building": [8]}       # change the source ...
print("after adding building:", cfg.model.out_channels) # ... the interpolation follows (worked out when read)

broken = OmegaConf.create({"task_name": "${data.nam}-run", "data": {"name": "road"}})
try:
    print(broken.task_name)
except Exception as e:
    print(type(e).__name__ + ":", str(e).splitlines()[0])
