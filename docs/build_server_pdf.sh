#!/bin/sh
# Rebuild docs/CHISEL_SERVER_CHANGES.pdf from docs/CHISEL_SERVER_CHANGES.md after editing it:   sh docs/build_server_pdf.sh
# Needs pandoc and a Chromium browser (Microsoft Edge or Google Chrome) for the print to PDF.
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
tail -n +2 CHISEL_SERVER_CHANGES.md > "$tmp/body.md"            # the first line (# title) becomes the cover page
cp guide_print.css "$tmp/print.css"
printf 'img { max-width: 100%%; height: auto; }\n' >> "$tmp/print.css"     # pictures fit the page width
pandoc "$tmp/body.md" -f gfm -t html5 -s --embed-resources --resource-path=. --toc --toc-depth=2 \
  --metadata title="Chisel server: before, now, and SegFormer" \
  --metadata subtitle="What changed in the model server, where, and how to switch to SegFormer" \
  --metadata date="Generated from docs/CHISEL_SERVER_CHANGES.md, $(date +%Y-%m-%d)" --metadata toc-title="Contents" \
  -c "$tmp/print.css" -o "$tmp/CHISEL_SERVER_CHANGES.html"
for b in "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge" \
         "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" chromium google-chrome; do
  if command -v "$b" >/dev/null 2>&1 || [ -x "$b" ]; then
    "$b" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf="$PWD/CHISEL_SERVER_CHANGES.pdf" "file://$tmp/CHISEL_SERVER_CHANGES.html" 2>/dev/null
    rm -rf "$tmp"; echo "written docs/CHISEL_SERVER_CHANGES.pdf"; exit 0
  fi
done
echo "no Edge/Chrome found: open $tmp/CHISEL_SERVER_CHANGES.html in a browser and print to PDF" >&2; exit 1
