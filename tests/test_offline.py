"""CHISEL_OFFLINE (src/common/offline.py): config rewrite, local weights and data, provenance check. No network, no data.

  python -m pytest tests/test_offline.py"""
import json
import sys
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import offline  # noqa: E402
from src.model_factory import build_model  # noqa: E402


def _cfg(*extra):
    with initialize_config_dir(config_dir=str(ROOT / "conf"), version_base=None):
        return compose("config", overrides=["data=oem_road", "encoder=resnet34_imagenet", *extra])


def test_online_changes_nothing(monkeypatch):
    monkeypatch.delenv("CHISEL_OFFLINE", raising=False)
    cfg = _cfg()
    offline.apply(cfg)
    assert cfg.clearml.enabled and cfg.pretrain.source == "smp" and cfg.model.encoder_weights == "imagenet"


@pytest.mark.parametrize("value, enabled", [("1", False), ("record", True)])
def test_offline_switches_clearml_and_uses_local_weights(monkeypatch, tmp_path, value, enabled):
    torch.save(build_model(_cfg("model.encoder_weights=null")).encoder.state_dict(), tmp_path / "resnet34_imagenet.pth")
    monkeypatch.setenv("CHISEL_OFFLINE", value)
    monkeypatch.setenv("CHISEL_WEIGHTS", str(tmp_path))
    cfg = _cfg("clearml.execute_remotely=true", f"clearml.enabled={str(not enabled).lower()}")
    offline.apply(cfg)
    assert cfg.clearml.enabled is enabled and cfg.clearml.execute_remotely is False
    assert cfg.model.encoder_weights is None and cfg.pretrain.source == "local"
    assert cfg.pretrain.path == str(tmp_path / "resnet34_imagenet.pth")
    build_model(cfg)                    # loads the file strictly, downloads nothing


@pytest.mark.parametrize("arch, encoder", [("unet", "resnet34_imagenet"), ("segformer", "mit_b0_imagenet")])
def test_offline_local_weights_load_into_every_encoder_family(monkeypatch, tmp_path, arch, encoder):
    """SegFormer's encoder (smp MixVisionTransformerEncoder) has its own load_state_dict without `strict`: the
    offline path crashed with a TypeError for every mit_b* encoder (found on the Ubuntu 20.04 offline test)."""
    extra = [f"architecture={arch}", f"encoder={encoder}"]
    trained = build_model(_cfg(*extra, "model.encoder_weights=null")).encoder.state_dict()
    torch.save(trained, tmp_path / f"{encoder}.pth")
    monkeypatch.setenv("CHISEL_OFFLINE", "1")
    monkeypatch.setenv("CHISEL_WEIGHTS", str(tmp_path))
    cfg = _cfg(*extra)
    offline.apply(cfg)
    loaded = build_model(cfg).encoder.state_dict()
    assert all(torch.equal(loaded[k], v) for k, v in trained.items())   # the file's weights, not a fresh init


def test_offline_without_the_weight_file_says_how_to_make_it(monkeypatch, tmp_path):
    monkeypatch.setenv("CHISEL_OFFLINE", "1")
    monkeypatch.setenv("CHISEL_WEIGHTS", str(tmp_path))
    with pytest.raises(SystemExit, match="src.export_weights --encoder resnet34 --weights imagenet"):
        offline.apply(_cfg())


def test_local_dataset_by_id_then_by_folder_name(monkeypatch, tmp_path):
    monkeypatch.setenv("CHISEL_DATA", str(tmp_path))
    (tmp_path / "oem_416").mkdir()
    assert offline.local_dataset("abc123", "./data/oem_416") == tmp_path / "oem_416"
    (tmp_path / "abc123").mkdir()
    assert offline.local_dataset("abc123", "./data/oem_416") == tmp_path / "abc123"
    with pytest.raises(SystemExit, match="<CHISEL_DATA>/zzz/"):
        offline.local_dataset("zzz", "./nope")


def _prov(commit="a" * 40, sha="s1", torch_v="2.5.1"):
    return {"task_id": "t1", "commit": commit, "uncommitted_changes": False, "packages": {"torch": torch_v},
            "data_sha256": {"train": sha, "val": "v"}, "data_tiles": {"train": 10, "val": 2}}


def test_provenance_same_and_different(tmp_path):
    (tmp_path / "provenance.json").write_text(json.dumps(_prov()))
    assert offline.check_provenance([tmp_path], _prov()) == []
    diffs = offline.check_provenance([tmp_path], _prov(commit="b" * 40, sha="s2", torch_v="2.6.0"))
    assert [d.split(":")[0] for d in diffs] == ["code", "data", "package"]
    assert "git checkout aaaaaaaaaa" in diffs[0]
    assert offline.check_provenance([tmp_path / "missing"], _prov()) == []     # no provenance.json: nothing to check
