"""Lessons 5-7: a Hydra app.   python docs/learn_hydra/lesson_5_app.py [overrides]"""
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

OmegaConf.register_new_resolver("len", lambda x: len(x) if x else 1, replace=True)


@hydra.main(config_path="conf", config_name="config", version_base="1.3")   # conf/ next to this file
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg, resolve=True))
    hc = HydraConfig.get()                                                  # what Hydra knows about this run
    print("choices:", {k: v for k, v in hc.runtime.choices.items() if not k.startswith("hydra")})
    print("overrides:", list(hc.overrides.task))
    print("output dir:", hc.runtime.output_dir)


if __name__ == "__main__":
    main()
