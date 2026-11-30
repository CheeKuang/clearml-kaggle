"""Black edges and random rescale (src/data/production_geometry.py): image and label stay in step, the label stays 0 / 1.

  .venv/bin/python -m pytest tests/test_production_geometry.py"""
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from src.data.production_geometry import blank_edges, rescale
from src.data.tiles import train_transform

CFG = OmegaConf.load(Path(__file__).resolve().parents[1] / "conf/config.yaml")
SIZE = 416


def tile():
    """image = 3 bright channels, mask = a big square in the middle; image is 1 exactly where the mask is 1."""
    mask = torch.zeros(1, SIZE, SIZE)
    mask[:, 100:300, 100:300] = 1
    return (mask * 0.8 + 0.1).repeat(3, 1, 1), mask


def test_both_effects_are_off_by_default_so_old_runs_stay_reproducible():
    assert CFG.augment.edges.enabled is False and CFG.augment.scale.enabled is False
    for key in ("augment.edges.enabled", "augment.scale.enabled"):
        assert key in CFG.clearml.tunable


def test_blank_edges_with_p_zero_changes_nothing():
    x, y = tile()
    x2, y2 = blank_edges(OmegaConf.create({"p": 0.0, "max_frac": 0.4}))(x.clone(), y.clone())
    assert torch.equal(x2, x) and torch.equal(y2, y)


def test_blank_edges_blacks_out_image_and_label_together():
    torch.manual_seed(0)
    x = torch.ones(3, SIZE, SIZE)
    y = torch.ones(1, SIZE, SIZE)
    f = blank_edges(OmegaConf.create({"p": 1.0, "max_frac": 0.4}))
    blanked = []
    for _ in range(60):                                           # bands and circles both turn up
        x2, y2 = f(x.clone(), y.clone())
        black = x2[0] == 0
        assert torch.equal(y2[0] == 0, black)                      # label is 0 exactly where the image is black
        assert (x2[:, ~black] == 1).all()                          # nothing else changes
        blanked.append(black.float().mean().item())
    assert min(blanked) > 0 and max(blanked) < 0.75                # always something, never most of the tile


def test_a_circle_leaves_the_middle_and_blacks_the_corners():
    torch.manual_seed(1)
    from src.data.production_geometry import _keep_circle
    keep = _keep_circle(SIZE, SIZE, 0.4)
    assert keep[SIZE // 2, SIZE // 2] and not keep[0, 0] and not keep[-1, -1]


def test_rescale_with_range_1_is_the_identity():
    x, y = tile()
    x2, y2 = rescale(OmegaConf.create({"p": 1.0, "range": [1.0, 1.0]}))(x.clone(), y.clone())
    assert torch.allclose(x2, x) and torch.equal(y2, y)


@pytest.mark.parametrize("rng", [[1.1, 1.25], [0.8, 0.9]])
def test_rescale_keeps_size_label_binary_and_in_step_with_the_image(rng):
    torch.manual_seed(2)
    x, y = tile()
    f = rescale(OmegaConf.create({"p": 1.0, "range": rng}))
    for _ in range(20):
        x2, y2 = f(x.clone(), y.clone())
        assert x2.shape == (3, SIZE, SIZE) and y2.shape == (1, SIZE, SIZE)
        assert set(torch.unique(y2).tolist()) <= {0.0, 1.0}
        assert ((x2[0] - 0.1) / 0.8 - y2[0]).abs().gt(0.5).float().mean() < 0.02    # only the blurred rim may disagree


def test_zooming_out_pads_with_black_and_label_0():
    torch.manual_seed(3)
    x, y = tile()
    x2, y2 = rescale(OmegaConf.create({"p": 1.0, "range": [0.5, 0.5]}))(x.clone(), y.clone())
    black = (x2 == 0).all(0)
    assert black.float().mean() > 0.7 and (y2[0][black] == 0).all()          # half the side: 75 % of the area is padding


def test_train_transform_stays_the_same_when_both_are_off_and_composes_when_on():
    a = OmegaConf.to_container(CFG.augment, resolve=True)
    x, y = tile()
    assert train_transform(OmegaConf.create(a))(x.clone(), y.clone())[0].shape == x.shape
    a["scale"]["enabled"] = a["edges"]["enabled"] = True
    a["scale"]["p"] = a["edges"]["p"] = 1.0
    torch.manual_seed(4)
    x2, y2 = train_transform(OmegaConf.create(a))(x.clone(), y.clone())
    assert x2.shape == x.shape and y2.shape == y.shape and set(torch.unique(y2).tolist()) <= {0.0, 1.0}
    assert (x2 == 0).any()                                                    # something was blacked out
