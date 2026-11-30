#!/bin/sh
# Rebuild docs/pdf/<NAME>.pdf from docs/<NAME>.md after editing it:   sh docs/build/build.sh NAME   (or: all)
# Needs pandoc and a Chromium browser (Microsoft Edge or Google Chrome) for the print to PDF.
set -eu
cd "$(dirname "$0")/.."                                   # docs/

# NAME | toc depth | title | subtitle
meta() { case "$1" in
  GUIDE)               echo "2|Chisel-segmentation pipeline: beginner handbook|ClearML + Hydra + Kaggle. One model per class for the Chisel server." ;;
  GATES_EXPLAINED)     echo "2|The gates explained|What src/gates checks, with worked examples" ;;
  DATASET_CHECKLIST)   echo "2|Dataset checklist|What to look for before you train a model on a dataset: a beginner's guide" ;;
  CLEARML_HOW_IT_WORKS) echo "2|How this project runs on ClearML|From one run to the gated per-class pipeline" ;;
  CLEARML_LEARNING_NOTES) echo "2|ClearML learning notes|OEM segmentation: SegFormer vs Unet" ;;
  CHISEL_SERVER_CHANGES) echo "2|Chisel server: before, now, and SegFormer|What changed in the model server, where, and how to switch to SegFormer" ;;
  CONFIG_TO_TRAIN)     echo "1|How config.yaml gets into train.py|Hydra, step by step, with one running example" ;;
  HYDRA_STEP_BY_STEP)  echo "1|Hydra and OmegaConf step by step, using this repo|Ten short lessons, each run for real, each tied to your own conf/ and src/" ;;
  CLEARML_STEP_BY_STEP) echo "1|ClearML step by step, using this repo|Nine short lessons, each run for real, each tied to your own code" ;;
  PIPELINE_START_TO_END) echo "1|The Chisel pipeline, start to end|One road crop from the satellite photo to the Chisel map, with the code at every step" ;;
  CHISEL_EXPLAINED)    echo "1|How Chisel really works|Old YOLO, new and flex, side by side, with two real Singapore crops through all three servers" ;;
  ONNX_EXPLAINED)      echo "1|ONNX explained|From a trained model to the file the Chisel server runs, with one road model at every step" ;;
  PIPELINE_LAUNCH_EXAMPLE) echo "1|How pipeline.py runs|One launch (road + water) from the command line to the ClearML steps, with the real dry-run output" ;;
  *) return 1 ;; esac; }

build_one() {
  name=$1
  m=$(meta "$name") || { echo "unknown doc '$name'. Known: GUIDE GATES_EXPLAINED DATASET_CHECKLIST CLEARML_HOW_IT_WORKS CLEARML_LEARNING_NOTES CHISEL_SERVER_CHANGES CONFIG_TO_TRAIN PIPELINE_START_TO_END CLEARML_STEP_BY_STEP HYDRA_STEP_BY_STEP PIPELINE_LAUNCH_EXAMPLE ONNX_EXPLAINED CHISEL_EXPLAINED" >&2; exit 1; }
  depth=${m%%|*}; rest=${m#*|}; title=${rest%%|*}; subtitle=${rest#*|}
  [ "$name" = GUIDE ] && python3 build/build_code_reference.py        # refresh Part 6 from the current code
  tmp=$(mktemp -d)
  tail -n +2 "$name.md" > "$tmp/body.md"                  # the first line (# title) becomes the cover page
  cp build/print.css "$tmp/print.css"
  printf 'img { max-width: 100%%; height: auto; }\n' >> "$tmp/print.css"   # pictures fit the page width
  pandoc "$tmp/body.md" -f gfm -t html5 -s --embed-resources --resource-path=. --toc --toc-depth="$depth" \
    --metadata title="$title" --metadata subtitle="$subtitle" \
    --metadata date="Generated from docs/$name.md, $(date +%Y-%m-%d)" --metadata toc-title="Contents" \
    -c "$tmp/print.css" -o "$tmp/$name.html"
  mkdir -p pdf
  for b in "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge" \
           "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" chromium google-chrome; do
    if command -v "$b" >/dev/null 2>&1 || [ -x "$b" ]; then
      "$b" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf="$PWD/pdf/$name.pdf" "file://$tmp/$name.html" 2>/dev/null
      rm -rf "$tmp"; echo "written docs/pdf/$name.pdf"; return 0
    fi
  done
  echo "no Edge/Chrome found: open $tmp/$name.html in a browser and print to PDF" >&2; exit 1
}

[ $# -ge 1 ] || { echo "usage: sh docs/build/build.sh NAME|all" >&2; exit 1; }
if [ "$1" = all ]; then
  for n in GUIDE GATES_EXPLAINED DATASET_CHECKLIST CLEARML_HOW_IT_WORKS CLEARML_LEARNING_NOTES CHISEL_SERVER_CHANGES CONFIG_TO_TRAIN PIPELINE_START_TO_END CLEARML_STEP_BY_STEP HYDRA_STEP_BY_STEP PIPELINE_LAUNCH_EXAMPLE ONNX_EXPLAINED CHISEL_EXPLAINED; do build_one "$n"; done
else build_one "$1"; fi
