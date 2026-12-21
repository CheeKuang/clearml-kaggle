"""python -m src.convert_dinov3_weights --src <meta dinov3 .pth> --out weights/dinov3_sat_vitl16_encoder.pth

Converts Meta's original DINOv3 ViT-L/16 checkpoint into the smp encoder state dict that the pipeline's
`pretrain.source: local` expects (conf/encoder/dinov3_sat_vitl16.yaml). Offline; needs only torch, timm, smp."""
from __future__ import annotations

import argparse
import contextlib
import io
from pathlib import Path

import segmentation_models_pytorch as smp
import torch
from timm.models.eva import checkpoint_filter_fn

ENCODER_NAME = "tu-vit_large_patch16_dinov3.sat493m"
# Meta keys with no counterpart in timm's inference model, each safe to drop.
DROPPABLE_SUFFIXES = (
    "mask_token",  # masked-image-modelling pretraining token, unused by the forward pass
    ".bias_mask",  # pretraining-time qkv bias mask, unused at inference
    ".periods",  # RoPE frequencies: timm rebuilds them from its own config
)
DROPPABLE_PREFIXES = ("local_cls_norm",)  # norm for local-crop pretraining only


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="Meta checkpoint, e.g. dinov3_vitl16_pretrain_sat493m-*.pth")
    parser.add_argument("--out", required=True, help="where to write the smp encoder state dict")
    args = parser.parse_args()

    meta = torch.load(args.src, map_location="cpu", weights_only=True)
    print(f"[convert] source tensors: {len(meta)}")

    encoder = smp.DPT(ENCODER_NAME, encoder_weights=None, classes=1).encoder
    target_keys = set(encoder.model.state_dict())

    dropped = sorted(k for k in meta if k.endswith(DROPPABLE_SUFFIXES) or k.startswith(DROPPABLE_PREFIXES))

    # timm skips qkv.bias when its model has no bias params; only valid if Meta's biases are all zero (distilled L).
    nonzero_bias = [k for k, v in meta.items() if k.endswith("attn.qkv.bias") and bool(v.ne(0).any())]
    has_bias_param = any(k.endswith("attn.q_bias") for k in target_keys)
    if nonzero_bias and not has_bias_param:
        raise RuntimeError(f"timm model has no qkv bias but {len(nonzero_bias)} checkpoint qkv.bias are non-zero")

    with contextlib.redirect_stdout(io.StringIO()):  # the filter prints one line per skipped qkv.bias
        converted = checkpoint_filter_fn(dict(meta), encoder.model)

    # Raises on a shape mismatch; missing / unexpected are checked explicitly below.
    result = encoder.model.load_state_dict(converted, strict=False)
    missing, unexpected = sorted(result.missing_keys), sorted(result.unexpected_keys)
    print(f"[convert] tensors loaded: {len(converted) - len(unexpected)} | missing: {len(missing)} | "
          f"unexpected: {len(unexpected)} | dropped from source: {len(dropped)} "
          f"| zero qkv.bias skipped: {sum(k.endswith('attn.qkv.bias') for k in meta) if not has_bias_param else 0}")
    if missing or unexpected:
        raise RuntimeError(f"conversion incomplete. missing={missing[:10]} unexpected={unexpected[:10]}")

    state = {k: v.detach().clone().contiguous() for k, v in encoder.state_dict().items()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, out)
    check = torch.load(out, map_location="cpu", weights_only=True)
    assert set(check) == set(encoder.state_dict()), "saved keys differ from the smp encoder keys"
    print(f"[convert] saved {out} ({out.stat().st_size / 1e6:.0f} MB, {len(check)} tensors)")


if __name__ == "__main__":
    main()
