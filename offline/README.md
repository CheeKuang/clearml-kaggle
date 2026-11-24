# Offline training

## A run from ClearML on a machine with no network (tested on macOS, 2026-11-23)

Every training run uploads an artifact **`run_config`**: a folder with the config the run really used
(`config.yaml`, after ClearML Overrides) and `provenance.json` (commit, package versions, data sha256).

Once, on the offline machine (by USB):
1. the repo at the commit you train with, and its packages
2. the encoder weights: `python -m src.export_weights --encoder resnet34 --weights imagenet` online,
   then copy `weights/` (one file per encoder; mit_b2 etc. the same way)
3. each dataset, as a folder named by its ClearML id:
   `python -c "from clearml import Dataset; print(Dataset.get(dataset_id='<id>').get_local_copy())"`
   online, then copy that folder to `$CHISEL_DATA/<id>/`

Environment of the offline machine:
```bash
export CHISEL_OFFLINE=1          # or =record: ClearML offline session zip, import later (below)
export CHISEL_DATA=/data         # <id>/ folders, or folders named like data.root (oem_416, loveda_multi)
export CHISEL_WEIGHTS=./weights  # default
```

Every run after that: download `run_config` from the task (Artifacts), unzip, USB, then
```bash
python -m src.training.train --config-path /media/usb/run_config --config-name config [train.epochs=50 ...]
```
`--config-path`, NOT `--config-dir`: with `--config-dir` Hydra still finds conf/config.yaml first and runs the
repo defaults. `--config-path` must be absolute (or relative to src/training/).

What the run prints: `[offline] ... config changes` (ClearML off, local weights) and `[reproduce]`, which compares
commit, packages and data sha256 with `provenance.json` and lists every difference.

Back online (only with `CHISEL_OFFLINE=record`): `python -m tools.import_offline <zip>`; the zip path is printed
at the end of the run ("Offline session stored in ..."). It holds metrics, logs, checkpoint, ONNX and run_config.

Runs from before `run_config` existed: use the artifact `resolved_config` (also after the Overrides) the same way,
`--config-name resolved_config`; there is no provenance to check. Not the `hydra_snapshot` artifact
(`.hydra/config.yaml`): Hydra writes it before ClearML applies the Overrides, so a cloned run's edits are missing.

## Offline ClearML server (draft)

Status: the local-weights path is tested (model builds with the network off). Everything else here is
written but NOT run: the wheelhouse, the Dockerfile and the self-hosted server are untested.

| Needs internet today | Offline replacement |
|---|---|
| ClearML server (app.clear.ml) | self-hosted ClearML server (docker-compose), `clearml.conf` hosts changed |
| code clone from GitHub | internal git server; the agent clones from it |
| `pip install` at task start | image built by `offline/Dockerfile` from `offline/build_wheelhouse.sh` |
| encoder weights from huggingface.co | `encoder=resnet34_local` + `python -m src.export_weights` (copy `weights/`) |
| dataset | `python -m src.data.upload --path <split folder>` against the internal server |
| base tasks | run `src.gates.domain_check`, `src.gates.serve_gate`, `src.training.train` once on the internal server |

Known pitfall: ClearML records the package versions of the machine that registered the task (the Mac) and the
agent installs exactly those. The offline image must contain the same versions, or the task must be
registered from a machine with the same environment, or requirements pinned from a file
(`Task.force_requirements_env_freeze`). Not done yet.
