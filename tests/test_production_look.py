import torch
from omegaconf import OmegaConf

from src.data.production_look import production_look
from src.data.tiles import train_transform

CFG = OmegaConf.load("conf/config.yaml").augment


def _all_on():
    a = OmegaConf.to_container(CFG.photometric)
    a.update({k: 1.0 for k in a if k.startswith("p_")}, enabled=True)
    return OmegaConf.create(a)


def test_image_changes_mask_does_not_and_range_is_kept():
    torch.manual_seed(0)
    x, y = torch.rand(3, 416, 416), (torch.rand(1, 416, 416) > 0.5).float()
    x2, y2 = production_look(_all_on())(x.clone(), y.clone())
    assert x2.shape == x.shape and x2.dtype == x.dtype
    assert torch.equal(y2, y)                                  # photometric only: the labels never move
    assert 0.0 <= float(x2.min()) and float(x2.max()) <= 1.0
    assert (x2 - x).abs().mean() > 0.01


def test_odd_sizes_work():
    torch.manual_seed(1)
    for h, w in [(320, 416), (97, 131), (640, 640)]:
        x2, _ = production_look(_all_on())(torch.rand(3, h, w), torch.zeros(1, h, w))
        assert x2.shape == (3, h, w)


def test_disabled_by_default_means_flips_only():
    a = OmegaConf.merge(CFG, {"hflip": 0.0, "vflip": 0.0, "rot90": False})
    x, y = torch.rand(3, 64, 64), torch.zeros(1, 64, 64)
    x2, _ = train_transform(a)(x.clone(), y)
    assert torch.equal(x2, x)                                  # enabled: false in conf/config.yaml -> unchanged
