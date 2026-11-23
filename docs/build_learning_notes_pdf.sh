#!/bin/sh
# Rebuild docs/CLEARML_LEARNING_NOTES.pdf from docs/CLEARML_LEARNING_NOTES.md:   sh docs/build_learning_notes_pdf.sh
# Same method as build_clearml_pdf.sh: pandoc to one HTML file, then Microsoft Edge / Chrome prints it to PDF.
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
tail -n +2 CLEARML_LEARNING_NOTES.md > "$tmp/body.md"            # the first line (# title) becomes the cover page
cp guide_print.css "$tmp/print.css"
printf 'img { max-width: 100%%; height: auto; border: 1px solid #dde3ea; }\n' >> "$tmp/print.css"
pandoc "$tmp/body.md" -f gfm -t html5 -s --embed-resources --resource-path=. --toc --toc-depth=2 \
  --metadata title="ClearML learning notes" \
  --metadata subtitle="OEM segmentation: SegFormer vs Unet" \
  --metadata date="Generated from docs/CLEARML_LEARNING_NOTES.md, $(date +%Y-%m-%d)" --metadata toc-title="Contents" \
  -c "$tmp/print.css" -o "$tmp/CLEARML_LEARNING_NOTES.html"
for b in "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge" \
         "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" chromium google-chrome; do
  if command -v "$b" >/dev/null 2>&1 || [ -x "$b" ]; then
    "$b" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf="$PWD/CLEARML_LEARNING_NOTES.pdf" "file://$tmp/CLEARML_LEARNING_NOTES.html" 2>/dev/null
    rm -rf "$tmp"; echo "written docs/CLEARML_LEARNING_NOTES.pdf"; exit 0
  fi
done
echo "no Edge/Chrome found: open $tmp/CLEARML_LEARNING_NOTES.html in a browser and print to PDF" >&2; exit 1
