"""python -m src.upload_dinov3_init [--src weights/dinov3_sat_vitl16_encoder.pth] [--out weights/dinov3_sat_vitl16_init.ckpt]

Wraps the converted DINOv3 encoder as a Lightning-style checkpoint ({"state_dict": {"model.encoder.<key>": ...}}), uploads
it to ClearML as an artifact and prints its URL: pass that URL as train.init_from (with train.init_part=encoder)."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from clearml import Task

PROJECT = "chisel-segmentation"
TASK_NAME = "dinov3-sat-vitl16-init"
ARTIFACT = "init_ckpt"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="weights/dinov3_sat_vitl16_encoder.pth")
    parser.add_argument("--out", default="weights/dinov3_sat_vitl16_init.ckpt")
    args = parser.parse_args()

    encoder = torch.load(args.src, map_location="cpu", weights_only=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {f"model.encoder.{key}": value for key, value in encoder.items()}}, out)
    print(f"[init] wrote {out} ({out.stat().st_size / 1e6:.0f} MB, {len(encoder)} tensors)", flush=True)

    task = Task.init(project_name=PROJECT, task_name=TASK_NAME, task_type=Task.TaskTypes.data_processing,
                     reuse_last_task_id=False, output_uri=True, auto_connect_frameworks=False)
    task.upload_artifact(ARTIFACT, artifact_object=str(out), wait_on_upload=True)
    url = task.artifacts[ARTIFACT].url
    task.close()
    print(f"[init] task {task.id}\n[init] url {url}")


if __name__ == "__main__":
    main()
