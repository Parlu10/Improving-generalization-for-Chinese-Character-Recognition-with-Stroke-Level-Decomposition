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

# Nome della run: numero proprio, con suffisso _finetune. Non derivato dal
# checkpoint di partenza, perche' run_finetuning_sweep.sh chiama questo script
# piu' volte dallo stesso INIT (LR diversi) e i nomi colliderebbero.
# Regex permissiva, coerente con utils/experiment_helper.py.
NEXT_EXP=$(ls runs/ 2>/dev/null | sed -n 's/^experiment\([0-9]\+\).*/\1/p' | sort -n | tail -1)
NEXT_EXP=$(( ${NEXT_EXP:-0} + 1 ))
RUN_NAME="experiment${NEXT_EXP}_finetune"

echo "=== Run name: $RUN_NAME ==="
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
    --run-name "$RUN_NAME" \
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
