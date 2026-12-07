#!/usr/bin/env bash
# QUT Australian Roads Dashcam Driving: 128 labelled clips, ~570 MB.
set -euo pipefail
mkdir -p data/qut
BASE="https://huggingface.co/datasets/qutegocentric/Australian_Roads_Dashcam_Driving/resolve/main"
for cat in Crash "Near Crash" Normal Outliers; do
  enc=$(python3 -c "import urllib.parse,sys;print(urllib.parse.quote(sys.argv[1]))" "$cat")
  files=$(curl -sS "https://huggingface.co/api/datasets/qutegocentric/Australian_Roads_Dashcam_Driving/tree/main/$enc" \
          | python3 -c "import json,sys;[print(f['path']) for f in json.load(sys.stdin) if f['path'].endswith('.mp4')]")
  for f in $files; do
    out="data/qut/$(echo "$f" | tr '/' '_')"
    [ -s "$out" ] || curl -sSL -o "$out" "$BASE/$enc/$(basename "$f")"
  done
done
ls data/qut | wc -l
