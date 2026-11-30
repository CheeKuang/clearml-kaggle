"""python -m src.export_weights [--encoder resnet34] [--weights imagenet] [--out weights/resnet34_imagenet.pth]

Run once while online: saves the pretrained encoder state dict to a plain file so training can build the
model without reaching the Hugging Face hub (conf/encoder/resnet34_local.yaml). Copy the file to the
offline environment (image, volume, or ClearML artifact)."""
from __future__ import annotations

import argparse
from pathlib import Path

import segmentation_models_pytorch as smp
import torch

parser = argparse.ArgumentParser() # create an argument parser for command-line options
parser.add_argument("--encoder", default="resnet34")
parser.add_argument("--weights", default="imagenet")
parser.add_argument("--out", default=None)
args = parser.parse_args()

out = Path(args.out or f"weights/{args.encoder}_{args.weights}.pth")
out.parent.mkdir(parents=True, exist_ok=True)
encoder = smp.encoders.get_encoder(args.encoder, weights=args.weights)    # any architecture: Unet cannot take every encoder
torch.save(encoder.state_dict(), out)
print(f"saved {out} ({out.stat().st_size / 1e6:.0f} MB)")
