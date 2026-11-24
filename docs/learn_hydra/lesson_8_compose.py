"""Lesson 8: build a config without @hydra.main (compose).   python docs/learn_hydra/lesson_8_compose.py"""
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("len", lambda x: len(x) if x else 1, replace=True)
conf = str(Path(__file__).resolve().parent / "conf")             # must be an absolute path

with initialize_config_dir(config_dir=conf, version_base="1.3"):
    road = compose("config", overrides=["data=road", "loss=road"])
    building = compose("config", overrides=["data=building"])
    print("road    :", road.task_name, dict(road.loss), road.model.out_channels)
    print("building:", building.task_name, dict(building.loss), building.model.out_channels)

    # what init_clearml's recompose does: the original command line, minus the keys ClearML changed, plus their new values
    cli = ["train.epochs=5", "data=road"]
    changed = {"data": "building", "loss": "road"}                # pretend these came back from the ClearML Overrides
    kept = [o for o in cli if o.split("=")[0] not in changed]
    final = compose("config", overrides=kept + [f"{k}={v}" for k, v in changed.items()])
    print("recompose overrides:", kept + [f"{k}={v}" for k, v in changed.items()])
    print("recomposed:", final.task_name, "epochs", final.train.epochs, "bce", final.loss.bce_weight)
