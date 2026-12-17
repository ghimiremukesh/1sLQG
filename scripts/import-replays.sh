#!/bin/sh
# Convert the silent replays from the companion research repository.
set -eu
cd "$(dirname "$0")/.."
source_dir="${1:?Pass the path to the main checkout}/docs/assets/gallery"
mkdir -p assets/replays
for name in landing navigation cartpole flight-bullet flight-landing manipulation; do
  ffmpeg -nostdin -hide_banner -loglevel error -y \
    -i "$source_dir/$name.gif" -an -vf fps=10 \
    -c:v libx264 -preset slow -crf 15 -pix_fmt yuv420p -movflags +faststart \
    "assets/replays/$name.mp4"
  ffmpeg -nostdin -hide_banner -loglevel error -y \
    -i "$source_dir/$name.gif" -frames:v 1 -compression_level 9 \
    "assets/replays/$name.png"
done
