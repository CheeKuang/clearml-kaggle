"""Lesson 3: merge (later wins) and struct mode (typos fail).   python docs/learn_hydra/lesson_3_merge_struct.py"""
from omegaconf import OmegaConf

default = OmegaConf.create({"loss": {"bce_weight": 0.5, "dice_weight": 0.5, "pos_weight": None},
                            "sweep": {"tta": ["none", "flip", "d4"]}})
road = OmegaConf.create({"loss": {"bce_weight": 0.3, "dice_weight": 0.7, "pos_weight": 3.0}})
cli = OmegaConf.from_dotlist(["loss.bce_weight=0.4", "sweep.tta=[none]"])     # like a command line

cfg = OmegaConf.merge(default, road, cli)               # left to right: the later one wins
print(OmegaConf.to_yaml(cfg))

OmegaConf.set_struct(cfg, True)                         # Hydra does this to every config it builds
for attempt in ("cfg.loss.bce_wieght = 0.1",
                "OmegaConf.merge(cfg, OmegaConf.from_dotlist(['loss.focal=1']))"):
    try:
        exec(attempt)
        print("accepted:", attempt)
    except Exception as e:
        print(f"{attempt}\n  -> {type(e).__name__}: {str(e).splitlines()[0]}")
