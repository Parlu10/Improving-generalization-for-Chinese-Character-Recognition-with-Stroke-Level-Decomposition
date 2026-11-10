#!/bin/bash
set -euo pipefail
export PYTHONUNBUFFERED=1

INIT=""
EPOCHS=3
LR_SCALE=""
FINETUNE_LR=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --init-weights-from)
            INIT="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --finetune-lr-scale)
            LR_SCALE="$2"
            shift 2
            ;;
        --finetune-lr)
            FINETUNE_LR="$2"
            shift 2
            ;;
        *)
            echo "Argomento sconosciuto: $1"
            echo "Uso: $0 --init-weights-from <checkpoint.pt> [--epochs N] [--finetune-lr-scale N] [--finetune-lr N]"
            exit 1
            ;;
    esac
done

if [ -z "$INIT" ]; then
    echo "ERRORE: --init-weights-from è obbligatorio"
    echo "Uso: $0 --init-weights-from <checkpoint.pt> [--epochs N] [--finetune-lr-scale N] [--finetune-lr N]"
    exit 1
fi

if [ ! -f "$INIT" ]; then
    echo "ERRORE: File checkpoint non trovato: $INIT"
    exit 1
fi

CHECKPOINT_DIR="checkpoints/exp_finetune"
mkdir -p "$CHECKPOINT_DIR"

# Il nome della run e' derivato da train.py: se il pretrained e'
# experiment{P}_epoch{E}.pt (o *_phaseB_epoch{E}.pt), la run si chiama
# experiment{P}_ft{K} con K contatore per-parent (scan di runs/). Cosi'
# piu' fine-tuning dallo stesso pretrained non collidono e restano
# riconducibili al parent.

echo "=== Checkpoint di partenza: $INIT ==="
echo "=== Fine-tuning su dati reali (${EPOCHS} epochs) ==="
echo "=== Checkpoint dir: $CHECKPOINT_DIR ==="
LR_SCALE_ARGS=()
if [ -n "$LR_SCALE" ]; then
    LR_SCALE_ARGS+=(--finetune-lr-scale "$LR_SCALE")
    echo "=== Finetune LR scale: $LR_SCALE ==="
fi
if [ -n "$FINETUNE_LR" ]; then
    LR_SCALE_ARGS+=(--finetune-lr "$FINETUNE_LR")
    echo "=== Finetune LR (assoluto): $FINETUNE_LR ==="
fi
python train.py \
    --train-mode real \
    --init-weights-from "$INIT" \
    --num-epochs "$EPOCHS" \
    --checkpoint-dir "$CHECKPOINT_DIR" \
    "${LR_SCALE_ARGS[@]}"

echo ""
echo "=== Trovato checkpoint finale (ultimo salvato = miglior val CER) ==="
shopt -s nullglob
ckpt_files=("$CHECKPOINT_DIR"/*.pt)
if [ ${#ckpt_files[@]} -eq 0 ]; then
    echo "ERROR: nessun checkpoint prodotto in $CHECKPOINT_DIR" >&2
    exit 1
fi
FINAL_CKPT=$(ls -t "$CHECKPOINT_DIR"/*.pt | head -1)
echo "Checkpoint finale: $FINAL_CKPT"

echo ""
echo "=== Generazione support samples ==="
python -m data.generate_support_samples --checkpoint="$FINAL_CKPT"

echo "=== Inference (run 1/3) ==="
python inference.py --checkpoint "$FINAL_CKPT"

echo "=== Inference (run 2/3) ==="
python inference.py --checkpoint "$FINAL_CKPT"

echo "=== Inference (run 3/3) ==="
python inference.py --checkpoint "$FINAL_CKPT"

echo ""
echo "=== Pipeline completata ==="
echo "Checkpoint finale: $FINAL_CKPT"
