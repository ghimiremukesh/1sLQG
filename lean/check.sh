#!/bin/sh
set -eu
cd "$(dirname "$0")"
for file in Signaling/*.lean; do
  module="Signaling.${file#Signaling/}"
  grep -Fxq "import ${module%.lean}" Signaling.lean || {
    echo "Missing import for $file" >&2
    exit 1
  }
done
lake build Signaling
lake env lean -DwarningAsError=true Audit.lean
