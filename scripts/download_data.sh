#!/usr/bin/env bash
# Downloads the PlantVillage dataset from Kaggle into data/.
# Result: data/plantvillage dataset/color/<class folders>
#
# Requires a Kaggle API token:
#   1. kaggle.com -> Settings -> API -> "Create Legacy API Key" (downloads kaggle.json)
#   2. mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
#
# Run from the repository root:  bash scripts/download_data.sh

set -euo pipefail

DATASET="abdallahalidev/plantvillage-dataset"
DATA_DIR="data"
TARGET="$DATA_DIR/plantvillage dataset/color"

if [ -d "$TARGET" ]; then
  echo "Dataset already present at '$TARGET'. Nothing to do."
  exit 0
fi

if ! command -v kaggle >/dev/null 2>&1; then
  echo "Kaggle CLI not found. Activate the virtual environment and run: pip install -r requirements.txt"
  exit 1
fi

mkdir -p "$DATA_DIR"
echo "Downloading $DATASET (about 2 GB zipped)..."
kaggle datasets download "$DATASET" -p "$DATA_DIR" --unzip

if [ ! -d "$TARGET" ]; then
  echo "Download finished but '$TARGET' was not found. Check the contents of $DATA_DIR/."
  exit 1
fi

# Only the color images are used; remove the other two versions to save ~2.5 GB.
rm -rf "$DATA_DIR/plantvillage dataset/grayscale" "$DATA_DIR/plantvillage dataset/segmented"

echo "Done. Images are in '$TARGET'."