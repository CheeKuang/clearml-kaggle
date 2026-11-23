#!/bin/sh
# Rebuild docs/CLEARML_HOW_IT_WORKS.pdf from docs/CLEARML_HOW_IT_WORKS.md after editing it:   sh docs/build_clearml_pdf.sh
# Needs pandoc and a Chromium browser (Microsoft Edge or Google Chrome) for the print to PDF.
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
tail -n +2 CLEARML_HOW_IT_WORKS.md > "$tmp/body.md"            # the first line (# title) becomes the cover page
cp guide_print.css "$tmp/print.css"
printf 'img { max-width: 100%%; height: auto; }\n' >> "$tmp/print.css"     # pictures fit the page width
pandoc "$tmp/body.md" -f gfm -t html5 -s --embed-resources --resource-path=. --toc --toc-depth=2 \
  --metadata title="How this project runs on ClearML" \
  --metadata subtitle="From one run to the gated per-class pipeline" \
  --metadata date="Generated from docs/CLEARML_HOW_IT_WORKS.md, $(date +%Y-%m-%d)" --metadata toc-title="Contents" \
  -c "$tmp/print.css" -o "$tmp/CLEARML_HOW_IT_WORKS.html"
for b in "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge" \
         "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" chromium google-chrome; do
  if command -v "$b" >/dev/null 2>&1 || [ -x "$b" ]; then
    "$b" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf="$PWD/CLEARML_HOW_IT_WORKS.pdf" "file://$tmp/CLEARML_HOW_IT_WORKS.html" 2>/dev/null
    rm -rf "$tmp"; echo "written docs/CLEARML_HOW_IT_WORKS.pdf"; exit 0
  fi
done
echo "no Edge/Chrome found: open $tmp/CLEARML_HOW_IT_WORKS.html in a browser and print to PDF" >&2; exit 1
