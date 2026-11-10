#!/bin/bash
# Esperimenti secondo il protocollo del paper:
#   train = prime m classi delle 3755 canoniche (HWDB), m in {500,1000,1500,2000,2755}
#   test  = ultime 1000 classi canoniche, campioni ICDAR (competition_samples.pkl)
# Lo split viene ricalcolato a ogni run (create_split e' deterministico per seed).
# Lo fine-tuning non usa validation set (--val-ratio 0): non esiste model
# selection sull'epoca, quindi il default e' 1 epoca di training.
#
# Il training e' sempre un fine-tuning dal checkpoint di pretrain (train.py
# gestisce LR ridotto = finetune_lr_scale x peak_lr e il naming
# experiment{P}_ft{K} con contatore per-parent su runs/).
#
# Uso: ./run_paper_experiment.sh [M_VALUES] [EPOCHS] PRETRAIN_CKPT
#   ./run_paper_experiment.sh "" "" checkpoints/paper_pretrain/experiment134_epoch3.pt   # tutti i 5 m, 1 epoca
#   ./run_paper_experiment.sh 500 1 checkpoints/paper_pretrain/experiment134_epoch3.pt
#   ./run_paper_experiment.sh "500 1000" 3 checkpoints/paper_pretrain/experiment134_epoch3.pt
set -uo pipefail
export PYTHONUNBUFFERED=1

M_VALUES="${1:-500 1000 1500 2000 2755}"
EPOCHS="${2:-1}"
PRETRAIN_CKPT="${3:-}"

if [ -z "$PRETRAIN_CKPT" ]; then
    echo "Usage: $0 [M_VALUES] [EPOCHS] PRETRAIN_CKPT" >&2
    echo "PRETRAIN_CKPT e' obbligatorio (checkpoint dal pretrain sintetico)" >&2
    exit 1
fi

if [ ! -f "$PRETRAIN_CKPT" ]; then
    echo "Checkpoint di pretrain non trovato: $PRETRAIN_CKPT" >&2
    exit 1
fi

SAMPLES_FILE="competition_samples.pkl"

FAIL_LOG="paper_failures.log"
: > "$FAIL_LOG"

SUCCESS=()
FAILED=()

for M in $M_VALUES; do
    echo ""
    echo "============================================================"
    echo "=== Paper experiment: m=$M (${EPOCHS} epochs) ==="
    echo "============================================================"

    CHECKPOINT_DIR="checkpoints/paper_m${M}"
    mkdir -p "$CHECKPOINT_DIR"

    if ! python train.py \
        --split-mode paper \
        --split-m "$M" \
        --val-ratio 0 \
        --num-epochs "$EPOCHS" \
        --init-weights-from "$PRETRAIN_CKPT" \
        --checkpoint-dir "$CHECKPOINT_DIR"; then
        echo "=== Training m=$M FALLITO (continua col prossimo m) ===" >&2
        echo "m=$M training fallito" >> "$FAIL_LOG"
        FAILED+=("$M")
        continue
    fi

    # Ultimo checkpoint salvato = ultima epoca (paper mode senza val set:
    # il checkpoint viene salvato a ogni epoca)
    shopt -s nullglob
    ckpt_files=("$CHECKPOINT_DIR"/*.pt)
    if [ ${#ckpt_files[@]} -eq 0 ]; then
        echo "=== m=$M: nessun checkpoint prodotto (continua col prossimo m) ===" >&2
        echo "m=$M nessun checkpoint" >> "$FAIL_LOG"
        FAILED+=("$M")
        continue
    fi
    FINAL_CKPT=$(ls -t "$CHECKPOINT_DIR"/*.pt | head -1)
    echo "Checkpoint finale: $FINAL_CKPT"

    echo "=== Generazione support samples ==="
    if ! python -m data.generate_support_samples --checkpoint="$FINAL_CKPT"; then
        echo "=== Support samples m=$M FALLITO (continua col prossimo m) ===" >&2
        echo "m=$M support samples fallito" >> "$FAIL_LOG"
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
            echo "=== Inference m=$M run ${RUN} FALLITA (continua col prossimo m) ===" >&2
            echo "m=$M inference run ${RUN} fallita" >> "$FAIL_LOG"
            FAILED+=("$M")
            continue 2
        fi
    done

    echo "=== m=$M completato ==="
    SUCCESS+=("$M")
done

echo ""
echo "============================================================"
echo "=== Riepilogo esperimenti paper ==="
echo "============================================================"
if [ ${#SUCCESS[@]} -gt 0 ]; then
    echo "Riusciti (${#SUCCESS[@]}): ${SUCCESS[*]}"
else
    echo "Riusciti: nessuno"
fi
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "Falliti (${#FAILED[@]}): ${FAILED[*]} (dettagli in $FAIL_LOG)"
    exit 1
else
    echo "Falliti: nessuno"
fi
