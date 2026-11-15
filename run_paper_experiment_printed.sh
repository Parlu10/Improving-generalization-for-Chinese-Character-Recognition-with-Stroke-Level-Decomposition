#!/bin/bash
# Paper protocol on the PrintedCZS (printed artistic characters) dataset:
#   train = first m classes of the 3,755 canonical characters (PrintedCZS train_m LMDB)
#   test  = last 1000 classes, evaluated on PrintedCZS test_1000
# The class zones are the same canonical GB2312 zones used for HWDB, so the
# split files (data/paper_m{M}.pt) are shared.
# Fine-tuning has no validation set (--val-ratio 0): no epoch selection, so
# the default is 1 training epoch.
#
# Training always starts from the synthetic pretrain checkpoint (train.py
# applies the reduced LR = finetune_lr_scale x peak_lr and names the run
# experiment{P}_{tag}_ft{K} with a per-parent counter on runs/).
#
# Usage: ./run_paper_experiment_printed.sh [M_VALUES] [EPOCHS] PRETRAIN_CKPT
#   ./run_paper_experiment_printed.sh "" "" checkpoints/paper_pretrain/experiment135_epoch4.pt
#   ./run_paper_experiment_printed.sh 500 1 checkpoints/paper_pretrain/experiment135_epoch4.pt
#   ./run_paper_experiment_printed.sh "500 1000" 2 checkpoints/paper_pretrain/experiment135_epoch4.pt
set -uo pipefail
export PYTHONUNBUFFERED=1

M_VALUES="${1:-500 1000 1500 2000 2755}"
EPOCHS="${2:-1}"
PRETRAIN_CKPT="${3:-}"

if [ -z "$PRETRAIN_CKPT" ]; then
    echo "Usage: $0 [M_VALUES] [EPOCHS] PRETRAIN_CKPT" >&2
    echo "PRETRAIN_CKPT is required (checkpoint from the synthetic pretrain)" >&2
    exit 1
fi

if [ ! -f "$PRETRAIN_CKPT" ]; then
    echo "Pretrain checkpoint not found: $PRETRAIN_CKPT" >&2
    exit 1
fi

SAMPLES_FILE="printed_samples.pkl"
if [ ! -f "data/$SAMPLES_FILE" ]; then
    echo "Samples pickle not found: data/$SAMPLES_FILE (run: python datasets/PrintedCZS_loader.py)" >&2
    exit 1
fi

RUN_TAG="print"

FAIL_LOG="printed_failures.log"
: > "$FAIL_LOG"

SUCCESS=()
FAILED=()

for M in $M_VALUES; do
    echo ""
    echo "============================================================"
    echo "=== PrintedCZS experiment: m=$M (${EPOCHS} epochs) ==="
    echo "============================================================"

    CHECKPOINT_DIR="checkpoints/printed_m${M}"
    mkdir -p "$CHECKPOINT_DIR"

    if ! python train.py \
        --samples "$SAMPLES_FILE" \
        --run-tag "$RUN_TAG" \
        --split-mode paper \
        --split-m "$M" \
        --val-ratio 0 \
        --num-epochs "$EPOCHS" \
        --init-weights-from "$PRETRAIN_CKPT" \
        --checkpoint-dir "$CHECKPOINT_DIR"; then
        echo "=== Training m=$M FAILED (continuing with next m) ===" >&2
        echo "m=$M training failed" >> "$FAIL_LOG"
        FAILED+=("$M")
        continue
    fi

    # Last saved checkpoint = last epoch (paper mode without val set:
    # a checkpoint is saved at every epoch)
    shopt -s nullglob
    ckpt_files=("$CHECKPOINT_DIR"/*.pt)
    if [ ${#ckpt_files[@]} -eq 0 ]; then
        echo "=== m=$M: no checkpoint produced (continuing with next m) ===" >&2
        echo "m=$M no checkpoint" >> "$FAIL_LOG"
        FAILED+=("$M")
        continue
    fi
    FINAL_CKPT=$(ls -t "$CHECKPOINT_DIR"/*.pt | head -1)
    echo "Final checkpoint: $FINAL_CKPT"

    echo "=== Generating support samples ==="
    if ! python -m data.generate_support_samples --checkpoint="$FINAL_CKPT"; then
        echo "=== Support samples m=$M FAILED (continuing with next m) ===" >&2
        echo "m=$M support samples failed" >> "$FAIL_LOG"
        FAILED+=("$M")
        continue
    fi

    for RUN in 1 2 3; do
        echo "=== Inference m=$M (run ${RUN}/3) ==="
        if ! python inference.py \
            --checkpoint "$FINAL_CKPT" \
            --samples "$SAMPLES_FILE" \
            --split-mode paper \
            --split-m "$M"; then
            echo "=== Inference m=$M run ${RUN} FAILED (continuing with next m) ===" >&2
            echo "m=$M inference run ${RUN} failed" >> "$FAIL_LOG"
            FAILED+=("$M")
            continue 2
        fi
    done

    echo "=== m=$M completed ==="
    SUCCESS+=("$M")
done

echo ""
echo "============================================================"
echo "=== PrintedCZS experiment summary ==="
echo "============================================================"
if [ ${#SUCCESS[@]} -gt 0 ]; then
    echo "Succeeded (${#SUCCESS[@]}): ${SUCCESS[*]}"
else
    echo "Succeeded: none"
fi
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "Failed (${#FAILED[@]}): ${FAILED[*]} (details in $FAIL_LOG)"
    exit 1
else
    echo "Failed: none"
fi
