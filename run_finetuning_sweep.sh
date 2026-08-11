#!/bin/bash
set -uo pipefail
export PYTHONUNBUFFERED=1

INIT=""
EPOCHS=3
VALUES="1 0.1 0.01"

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
        --values)
            VALUES="$2"
            shift 2
            ;;
        *)
            echo "Argomento sconosciuto: $1"
            echo "Uso: $0 --init-weights-from <checkpoint.pt> [--epochs N] [--values \"1 0.1 0.01\"]"
            exit 1
            ;;
    esac
done

if [ -z "$INIT" ]; then
    echo "ERRORE: --init-weights-from è obbligatorio"
    echo "Uso: $0 --init-weights-from <checkpoint.pt> [--epochs N] [--values \"1 0.1 0.01\"]"
    exit 1
fi

if [ ! -f "$INIT" ]; then
    echo "ERRORE: File checkpoint non trovato: $INIT"
    exit 1
fi

FAIL_LOG="sweep_failures.log"
: > "$FAIL_LOG"

SUCCESS=()
FAILED=()

for VALUE in $VALUES; do
    echo ""
    echo "============================================================"
    echo "=== Finetune LR scale = $VALUE ==="
    echo "============================================================"
    if ./run_finetuningONLY.sh \
        --init-weights-from "$INIT" \
        --epochs "$EPOCHS" \
        --finetune-lr-scale "$VALUE"; then
        echo "=== Run con LR scale $VALUE riuscito ==="
        SUCCESS+=("$VALUE")
    else
        echo "=== Run con LR scale $VALUE FALLITO (continua col prossimo) ===" >&2
        echo "LR scale $VALUE fallito" >> "$FAIL_LOG"
        FAILED+=("$VALUE")
    fi
done

echo ""
echo "============================================================"
echo "=== Riepilogo sweep ==="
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
