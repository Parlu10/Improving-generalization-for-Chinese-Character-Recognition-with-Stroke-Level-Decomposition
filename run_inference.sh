#!/bin/bash
export PYTHONUNBUFFERED=1
set -e

CHECKPOINT=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --checkpoint)
            CHECKPOINT="$2"
            shift 2
            ;;
        *)
            echo "Argomento sconosciuto: $1"
            echo "Uso: $0 --checkpoint <file.pt>"
            exit 1
            ;;
    esac
done

if [ -z "$CHECKPOINT" ]; then
    echo "ERRORE: --checkpoint è obbligatorio"
    echo "Uso: $0 --checkpoint <file.pt>"
    exit 1
fi

if [ ! -f "$CHECKPOINT" ]; then
    echo "ERRORE: File checkpoint non trovato: $CHECKPOINT"
    exit 1
fi

echo "=== Checkpoint: $CHECKPOINT ==="

echo "=== Genero le support features ==="
python -m data.generate_support_samples --checkpoint="$CHECKPOINT"

echo "=== Inference (run 1/3) ==="
python inference.py --checkpoint "$CHECKPOINT"

echo "=== Inference (run 2/3) ==="
python inference.py --checkpoint "$CHECKPOINT"

echo "=== Inference (run 3/3) ==="
python inference.py --checkpoint "$CHECKPOINT"

echo "=== completato! ==="
