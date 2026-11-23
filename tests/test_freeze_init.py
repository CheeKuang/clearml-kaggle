"""train.freeze_encoder and train.init_from on small random models (CPU, no data, no ClearML).

  python tests/test_freeze_init.py"""
import sys
import tempfile
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.training.module import SegModule  # noqa: E402
from src.training.train import apply_init_and_freeze  # noqa: E402


def _cfg(*extra, arch="unet", encoder="resnet34_imagenet"):
    with initialize_config_dir(config_dir=str(ROOT / "conf"), version_base=None):
        return compose("config", overrides=["data=oem_road", f"architecture={arch}", f"encoder={encoder}", "model.encoder_weights=null",
                                            "clearml.enabled=false", *extra])


def _ckpt(path, cfg, seed):
    torch.manual_seed(seed)
    m = SegModule(cfg)
    torch.save({"state_dict": m.state_dict()}, path)
    return m


def _step(module):
    module.train(); module.on_train_epoch_start()
    opt = module.configure_optimizers()["optimizer"]
    x, y = torch.rand(2, 3, 64, 64), (torch.rand(2, 1, 64, 64) > 0.5).float()
    opt.zero_grad(); module.loss(module(x), y).backward(); opt.step()


def test_freeze_keeps_encoder_weights_and_batchnorm_stats_and_trains_the_decoder():
    cfg = _cfg("train.freeze_encoder=true"); torch.manual_seed(0); m = SegModule(cfg); apply_init_and_freeze(m, cfg)
    enc0 = {k: v.clone() for k, v in m.model.encoder.state_dict().items()}; dec0 = {k: v.clone() for k, v in m.model.decoder.state_dict().items()}
    _step(m)
    assert all(torch.equal(enc0[k], v) for k, v in m.model.encoder.state_dict().items()), "encoder weights or BatchNorm stats changed"
    assert any(not torch.equal(dec0[k], v) for k, v in m.model.decoder.state_dict().items()), "the decoder did not train"
    assert not any(p.requires_grad for p in m.model.encoder.parameters()) and all(p.requires_grad for p in m.model.decoder.parameters())


def test_without_freeze_the_encoder_trains():
    cfg = _cfg(); torch.manual_seed(0); m = SegModule(cfg); enc0 = {k: v.clone() for k, v in m.model.encoder.state_dict().items()}
    _step(m); assert any(not torch.equal(enc0[k], v) for k, v in m.model.encoder.state_dict().items())


def test_init_from_encoder_copies_only_the_encoder():
    with tempfile.TemporaryDirectory() as d:
        src = _ckpt(Path(d) / "a.ckpt", _cfg(), seed=1)
        cfg = _cfg(f"train.init_from={d}/a.ckpt", "train.init_part=encoder"); torch.manual_seed(2); m = SegModule(cfg)
        dec_before = {k: v.clone() for k, v in m.model.decoder.state_dict().items()}; apply_init_and_freeze(m, cfg)
        assert all(torch.equal(src.model.encoder.state_dict()[k], v) for k, v in m.model.encoder.state_dict().items())
        assert all(torch.equal(dec_before[k], v) for k, v in m.model.decoder.state_dict().items()), "the decoder must stay as it was"


def test_init_from_all_copies_everything_and_another_decoder_gets_the_encoder_only():
    with tempfile.TemporaryDirectory() as d:
        src = _ckpt(Path(d) / "a.ckpt", _cfg(), seed=1)
        cfg = _cfg(f"train.init_from={d}/a.ckpt", "train.init_part=all"); torch.manual_seed(2); m = SegModule(cfg); apply_init_and_freeze(m, cfg)
        assert all(torch.equal(src.state_dict()[k], v) for k, v in m.state_dict().items())
        cfg2 = _cfg(f"train.init_from={d}/a.ckpt", "train.freeze_encoder=true", arch="deeplabv3plus"); torch.manual_seed(3); m2 = SegModule(cfg2); apply_init_and_freeze(m2, cfg2)
        assert all(torch.equal(src.model.encoder.state_dict()[k], v) for k, v in m2.model.encoder.state_dict().items())   # Unet encoder -> DeepLabV3+


def test_a_checkpoint_from_another_encoder_is_refused():
    with tempfile.TemporaryDirectory() as d:
        _ckpt(Path(d) / "a.ckpt", _cfg(), seed=1)                                  # resnet34
        cfg = _cfg(f"train.init_from={d}/a.ckpt", arch="unet", encoder="mit_b0_imagenet")       # does not match
        try:
            cfg = _cfg(f"train.init_from={d}/a.ckpt"); import omegaconf  # noqa: F401
            cfg.model.encoder_name = "resnet18"; m = SegModule(cfg); apply_init_and_freeze(m, cfg)
        except Exception:
            return
        raise AssertionError("a resnet34 checkpoint must not load into a resnet18 encoder silently")


def test_freeze_then_unfreeze_trains_the_encoder_only_from_the_chosen_epoch():
    cfg = _cfg("train.freeze_encoder=true", "train.unfreeze_at_epoch=2"); torch.manual_seed(0); m = SegModule(cfg)
    for epoch in (0, 1):
        assert m.set_encoder_frozen(epoch) is True
        assert not any(p.requires_grad for p in m.model.encoder.parameters()) and not m.model.encoder.training
    enc_before = {k: v.clone() for k, v in m.model.encoder.state_dict().items()}
    m.train(); m.set_encoder_frozen(1); opt = m.configure_optimizers()["optimizer"]
    x, y = torch.rand(2, 3, 64, 64), (torch.rand(2, 1, 64, 64) > 0.5).float()
    opt.zero_grad(); m.loss(m(x), y).backward(); opt.step()
    assert all(torch.equal(enc_before[k], v) for k, v in m.model.encoder.state_dict().items()), "still frozen at epoch 1"
    assert m.set_encoder_frozen(2) is False                                                  # epoch 2: unfrozen
    assert all(p.requires_grad for p in m.model.encoder.parameters()) and m.model.encoder.training
    opt.zero_grad(); m.loss(m(x), y).backward(); opt.step()                                   # the same optimizer now moves the encoder
    assert any(not torch.equal(enc_before[k], v) for k, v in m.model.encoder.state_dict().items()), "the encoder must train after the unfreeze"


def test_the_encoder_can_learn_at_a_lower_rate():
    cfg = _cfg("optimizer.encoder_lr_mult=0.1"); m = SegModule(cfg); groups = m.configure_optimizers()["optimizer"].param_groups
    assert len(groups) == 2 and abs(groups[0]["lr"] - 3e-4) < 1e-12 and abs(groups[1]["lr"] - 3e-5) < 1e-12
    assert sum(len(g["params"]) for g in groups) == len(list(m.parameters()))               # every parameter is in exactly one group
    assert {id(p) for p in groups[1]["params"]} == {id(p) for p in m.model.encoder.parameters()}


def test_no_freeze_means_nothing_changes():
    m = SegModule(_cfg()); assert m.set_encoder_frozen(0) is False and all(p.requires_grad for p in m.parameters())


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"ok  {name}")
