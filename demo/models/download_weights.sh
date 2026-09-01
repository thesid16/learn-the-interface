#!/bin/bash
# Fetch the from-scratch model weights from this repo's GitHub Release (they're too large
# to commit directly: 19 MB-679 MB). Everything else in each model directory (tokenizer,
# meta, model card) already lives in git.
#
#   bash demo/models/download_weights.sh            # all four sizes
#   bash demo/models/download_weights.sh 10M 50M     # just these
set -eu
REPO="thesid16/learn-the-interface"
TAG="weights-v1"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SIZES=("$@")
if [ ${#SIZES[@]} -eq 0 ]; then
  SIZES=(10M 50M 125M 350M)
fi

for size in "${SIZES[@]}"; do
  dir="$HERE/scratch2_${size}"
  dest="$dir/weights.pt"
  if [ -f "$dest" ]; then
    echo "scratch2_${size}: already have weights.pt, skipping."
    continue
  fi
  mkdir -p "$dir"
  url="https://github.com/${REPO}/releases/download/${TAG}/scratch2_${size}.pt"
  echo "scratch2_${size}: downloading from ${url} ..."
  curl -fL --progress-bar -o "$dest" "$url"
done
echo "done."
