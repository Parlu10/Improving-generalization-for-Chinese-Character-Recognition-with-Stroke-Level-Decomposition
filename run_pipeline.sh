#!/bin/bash
export PYTHONUNBUFFERED=1
set -e

echo "=== Step 1: Training ==="
python train.py

echo "=== Step 2: Trovo il checkpoint più recente ==="
CHECKPOINT=$(ls -t *.pt | head -1)

if [ -z "$CHECKPOINT" ]; then
    echo "ERRORE: Nessun checkpoint trovato!"
    exit 1
fi

echo "Checkpoint trovato: $CHECKPOINT"

echo "=== Step 3: Genero le support features ==="
python -m data.generate_support_samples --checkpoint="$CHECKPOINT"

echo "=== Step 4: Inference (run 1/3) ==="
python inference.py --checkpoint "$CHECKPOINT"

echo "=== Step 5: Inference (run 2/3) ==="
python inference.py --checkpoint "$CHECKPOINT"

echo "=== Step 6: Inference (run 3/3) ==="
python inference.py --checkpoint "$CHECKPOINT"

echo "=== Pipeline completata! ==="
