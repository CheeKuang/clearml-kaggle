# docs

| Document | What it is |
|---|---|
| [CLEARML_STEP_BY_STEP.md](CLEARML_STEP_BY_STEP.md) | **start here if ClearML is new**: nine lessons with runnable scripts (`learn_clearml/`) and their real output |
| [HYDRA_STEP_BY_STEP.md](HYDRA_STEP_BY_STEP.md) | **then this if Hydra is new**: ten lessons on Hydra and OmegaConf with runnable scripts (`learn_hydra/`) and their real output |
| [PIPELINE_START_TO_END.md](PIPELINE_START_TO_END.md) | then this: one road crop from the photo to the Chisel map, with the code at every step |
| [PIPELINE_LAUNCH_EXAMPLE.md](PIPELINE_LAUNCH_EXAMPLE.md) | one launch of `src/orchestration/pipeline.py` (road + water), with the real `--dry-run` output |
| [ONNX_EXPLAINED.md](ONNX_EXPLAINED.md) | from the trained model to the file the server runs: export, parity, info file, int8 shrink, sha256, server-path IoU |
| [CHISEL_EXPLAINED.md](CHISEL_EXPLAINED.md) | how Chisel works end to end, and old YOLO vs new vs flex, with two real crops run through all three servers |
| [GUIDE.md](GUIDE.md) | the handbook: why the pipeline is built this way, step by step, troubleshooting, what is proven |
| [CONFIG_TO_TRAIN.md](CONFIG_TO_TRAIN.md) | how `conf/config.yaml` (Hydra) becomes the `cfg` that `train.py` reads |
| [GATES_EXPLAINED.md](GATES_EXPLAINED.md) | what each check in `src/gates` does, with worked examples |
| [DATASET_CHECKLIST.md](DATASET_CHECKLIST.md) | what to look for in a dataset before training |
| [CLEARML_HOW_IT_WORKS.md](CLEARML_HOW_IT_WORKS.md) | how the project runs on ClearML, from one run to the gated pipeline |
| [CLEARML_LEARNING_NOTES.md](CLEARML_LEARNING_NOTES.md) | notes from the OEM SegFormer vs Unet runs |
| [EXPERIMENT_TRACKING.md](EXPERIMENT_TRACKING.md) | what a ClearML Task records and how to read it |
| [CHISEL_SERVER_CHANGES.md](CHISEL_SERVER_CHANGES.md) | what changed in the Chisel model server and how to switch to SegFormer |
| [PRODUCTION_CHANGES.md](PRODUCTION_CHANGES.md) | the production-side changes for the segmentation models |
| [SINGAPORE_TEST_SET.md](SINGAPORE_TEST_SET.md) | the labelled Singapore test set, how to score models on it, and the loop for when production changes |

## Folders

- `pdf/` : PDF versions. Thirteen have a `.md` source above; `CHISEL_IMAGE_SIZE_AND_GSD`, `CHISEL_MODEL_SERVICE`, `CHISEL_OLD_VS_NEW`, `CLEARML_TRAINING_RUN_GUIDE`, `EXPERIMENT_TRACKING` and `PRODUCTION_CHANGES` are exports (no build script).
- `images/` : pictures used by the documents (`clearml_ss/` are ClearML screenshots).
- `learn_clearml/` : the lesson scripts of CLEARML_STEP_BY_STEP.md.
- `learn_hydra/` : the lesson scripts and practice `conf/` of HYDRA_STEP_BY_STEP.md.
- `learn_onnx/` : `tiny_onnx.py`, the nine-weight model of ONNX_EXPLAINED.md, section 14.
- `learn_chisel/` : `compare_servers.py`, which sends the same crops to the three Chisel servers (CHISEL_EXPLAINED.md).
- `build/` : PDF tooling.

## Rebuilding a PDF

```
sh docs/build/build.sh GUIDE          # one document: GUIDE, GATES_EXPLAINED, DATASET_CHECKLIST,
                                      #   CLEARML_HOW_IT_WORKS, CLEARML_LEARNING_NOTES,
                                      #   CHISEL_SERVER_CHANGES, CONFIG_TO_TRAIN,
                                      #   PIPELINE_START_TO_END, CLEARML_STEP_BY_STEP,
                                      #   HYDRA_STEP_BY_STEP, PIPELINE_LAUNCH_EXAMPLE, ONNX_EXPLAINED, CHISEL_EXPLAINED
sh docs/build/build.sh all
```

Needs pandoc and Microsoft Edge or Google Chrome. Building `GUIDE` also refreshes its "Part 6. Code reference"
(`build/build_code_reference.py`).
