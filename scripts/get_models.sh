#!/usr/bin/env sh
# Download the trained models into models/ and check each against
# configs/models.sha256, so no retraining is needed to run the pipeline.
#
#   models/yolo11s.pt, yolo11s-pose.pt   Ultralytics release v8.3.0 (AGPL-3.0)
#   models/wasb/wasb_padel_ac2.pth.tar   ball detector: WASB tennis weights
#                                        (MIT, NTT Communications) fine-tuned
#                                        here on matches A and C2
#   models/hits.pkl, models/inplay.pkl   hit scorer and in-play model
#
# Ours come from this repository's release $TAG. The two .pkl files are
# Python pickles, which can run code when loaded: a file whose checksum
# does not match is deleted, never kept. A file that is already there
# and matches is skipped. Needs curl; while the repository is private,
# the GitHub CLI (`gh auth login`) is used for our release.
set -eu

cd "$(dirname "$0")/.."
REPO=llirikcmb/padelcam
TAG=models-v1
ULTRALYTICS=https://github.com/ultralytics/assets/releases/download/v8.3.0

ok() {
    [ -f "$2" ] && [ "$(sha256sum "$2" | cut -d' ' -f1)" = "$1" ]
}

fetch() {
    name=$(basename "$1")
    case $name in
    yolo*) curl -fsSL -o "$2" "$ULTRALYTICS/$name" ;;
    *)
        curl -fsSL -o "$2" "https://github.com/$REPO/releases/download/$TAG/$name" 2>/dev/null ||
            { command -v gh >/dev/null 2>&1 &&
                gh release download "$TAG" -R "$REPO" -p "$name" -O "$2" --clobber; }
        ;;
    esac
}

failed=0
while read -r sum path; do
    [ -n "$sum" ] || continue
    if ok "$sum" "$path"; then
        echo "skip  $path"
        continue
    fi
    echo "get   $path"
    mkdir -p "$(dirname "$path")"
    tmp="$path.part"
    if fetch "$path" "$tmp" && ok "$sum" "$tmp"; then
        mv "$tmp" "$path"
    else
        rm -f "$tmp"
        echo "FAILED $path: download failed or checksum mismatch" >&2
        failed=1
    fi
done < configs/models.sha256
exit $failed
