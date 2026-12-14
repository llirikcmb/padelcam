#!/usr/bin/env sh
# Download the PadelTracker100 labels (CC BY 4.0, NTT and University of
# Oviedo, Zenodo record 17020011) into data/padeltracker100/labels/.
#
# The record holds only labels, scripts and a notebook. The two annotated
# videos (2022 World Padel Tour finals in Barcelona) were YouTube uploads by
# the authors and are private as of 2026-12-03, so the labels are used here
# for what needs no frames: training the stroke classifier on key-point
# sequences and as a reference for player positions and stroke statistics.
set -eu

cd "$(dirname "$0")/.."
DEST="${LABELS_DIR:-data/padeltracker100}"
BASE="https://zenodo.org/api/records/17020011/files"
mkdir -p "$DEST"

for f in labels.zip scripts.zip explore-padeltracker100-annotations.ipynb; do
    out="$DEST/$f"
    if [ -f "$out" ]; then
        echo "skip  $out"
        continue
    fi
    echo "get   $f"
    curl -sSfL -o "$out" "$BASE/$f/content"
done
[ -d "$DEST/labels" ] || unzip -q "$DEST/labels.zip" -d "$DEST/labels"
[ -d "$DEST/scripts" ] || unzip -q "$DEST/scripts.zip" -d "$DEST/scripts"
echo "labels in $DEST/labels"
