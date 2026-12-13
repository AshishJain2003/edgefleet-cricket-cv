#!/bin/bash
# Re-download every source video listed in data/manifests/sources.csv (video only, <=720p, mp4).
# Frame indices in all manifests refer to these exact downloads.
set -e
cd "$(dirname "$0")/.."
mkdir -p data/raw
tail -n +2 data/manifests/sources.csv | cut -d, -f1 | sed 's#^#https://www.youtube.com/watch?v=#' > data/raw/_urls.txt
yt-dlp --no-playlist --ignore-errors -f "bv*[height<=720][ext=mp4]/bv*[height<=720]/b[height<=720]" \
  -o "data/raw/%(id)s.%(ext)s" --download-archive data/raw/_archive.txt -a data/raw/_urls.txt
