#!/bin/bash
# Seen-character protocol (SLOGAN, IJCAI 2021):
#   train = full HWDB1.0-1.1 (all classes present in samples_data.pkl, no validation)
#   test  = ICDAR2013 (competition_samples.pkl), all 3,755 classes
#   report CACC on the full test set (Table 2) and on the non-confusable
#   subset (Table 6, 207,675 samples).
#
# Training starts from scratch (no --init-weights-from), uses the project
# recipe (AdamW + augmentation) and 1 model (not the paper's 10-model
# ensemble). With --val-ratio 0 no validation set is used: a checkpoint is
# saved at every epoch, and the checkpoint of the last epoch is evaluated.
#
# support_features.pkl is overwritten with the features extracted from the
# trained encoder (the Siamese matching for the 280 confusable characters).
#
# Usage: ./run_seen_icdar.sh [EPOCHS]
#   ./run_seen_icdar.sh        # 1 epoch (default)
#   ./run_seen_icdar.sh 5
set -euo pipefail
export PYTHONUNBUFFERED=1

EPOCHS="${1:-1}"
SAMPLES_FILE="samples_data.pkl"
TEST_SAMPLES="competition_samples.pkl"
RUN_NAME="seen_icdar"
CKPT_DIR="checkpoints/seen_icdar"
LOG_FILE="results/seen_icdar.log"

for f in "data/$SAMPLES_FILE" "data/$TEST_SAMPLES"; do
    if [ ! -f "$f" ]; then
        echo "Missing input file: $f" >&2
        exit 1
    fi
done

mkdir -p "$CKPT_DIR" results
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== Seen-character experiment (HWDB full -> ICDAR2013) ==="
echo "Epochs: $EPOCHS"

# 1) Training from scratch on all HWDB classes, no validation
python train.py \
    --samples "$SAMPLES_FILE" \
    --split-mode full \
    --val-ratio 0 \
    --num-epochs "$EPOCHS" \
    --run-name "$RUN_NAME" \
    --checkpoint-dir "$CKPT_DIR"

CKPT="$CKPT_DIR/${RUN_NAME}_epoch${EPOCHS}.pt"
if [ ! -f "$CKPT" ]; then
    echo "Checkpoint not found: $CKPT" >&2
    exit 1
fi
echo "Checkpoint: $CKPT"

# 2) Support features for the 280 confusable characters (overwrites the file)
python -m data.generate_support_samples --checkpoint "$CKPT"

# 3) ICDAR2013 split: test = all labels, train/val empty
python - <<'PY'
import torch
from datasets.pickle_utils import load_samples

samples = load_samples("competition_samples.pkl")
labels = sorted({s["tag_code"] for s in samples})
torch.save(
    {"train_chars": [], "val_chars": [], "test_chars": labels, "m": None},
    "data/icdar2013_split.pt",
)
print(f"ICDAR2013 split: {len(labels)} classes")
PY

# 4) Inference on the full ICDAR2013 test set
python inference.py \
    --checkpoint "$CKPT" \
    --samples "$TEST_SAMPLES" \
    --split-path data/icdar2013_split.pt

# 5) CACC on full / non-C / C, with the experiment index of this run
LATEST_PREDICTIONS=$(ls -t results/predictions*.csv | head -1)
EXPERIMENT=$(tail -1 results/stroke_length_stats.csv | cut -d, -f1)

python -m utils.eval_non_confusable \
    --predictions "$LATEST_PREDICTIONS" \
    --experiment "$EXPERIMENT" \
    --checkpoint "$CKPT" \
    --samples "$TEST_SAMPLES" \
    --split-path data/icdar2013_split.pt

echo "=== Done ==="
