#!/bin/bash
set -euo pipefail
export PYTHONUNBUFFERED=1

#./run_pipeline_phase.sh          # 3 epochs per phase
#./run_pipeline_phase.sh 5 3      # 5 epochs Phase A, 3 epoche Phase B

PHASE_A_EPOCHS="${1:-3}"
PHASE_B_EPOCHS="${2:-3}"

# Ogni lancio scrive in directory proprie, suffissate col prossimo experiment
# number (stesso criterio di numerazione di utils/experiment_helper.py, che
# scansiona runs/). Niente rm -rf: i run precedenti non vengono mai
# sovrascritti o cancellati.
NEXT_EXP=$(ls runs/ 2>/dev/null | sed -n 's/^experiment\([0-9]\+\)$/\1/p' | sort -n | tail -1)
NEXT_EXP=$(( ${NEXT_EXP:-0} + 1 ))

# Le due fasi condividono lo stesso numero base, cosi' resta leggibile il
# legame Phase A -> Phase B. Il suffisso _phaseB non viene contato da
# get_next_experiment_number(), che matcha solo ^experiment(\d+)$.
RUN_NAME="experiment${NEXT_EXP}"
RUN_NAME_PHASE_B="${RUN_NAME}_phaseB"

PHASE_A_DIR="checkpoints/exp_finetune_phaseA_${NEXT_EXP}"
PHASE_B_DIR="checkpoints/exp_finetune_phaseB_${NEXT_EXP}"

mkdir -p "$PHASE_A_DIR" "$PHASE_B_DIR"

echo "Checkpoint directories for this run:"
echo "  Phase A: $PHASE_A_DIR  (run: $RUN_NAME)"
echo "  Phase B: $PHASE_B_DIR  (run: $RUN_NAME_PHASE_B)"

echo "============================================================"
echo "Phase A: pretraining on synthetic data (${PHASE_A_EPOCHS} epochs)"
echo "============================================================"
python train.py \
    --train-mode synthetic \
    --init-weights-from null \
    --num-epochs "$PHASE_A_EPOCHS" \
    --run-name "$RUN_NAME" \
    --checkpoint-dir "$PHASE_A_DIR"

echo ""
echo "=== Finding best Phase A checkpoint (last saved = best val CER) ==="
shopt -s nullglob
phase_a_files=("$PHASE_A_DIR"/*.pt)
if [ ${#phase_a_files[@]} -eq 0 ]; then
    echo "ERROR: no checkpoint produced in $PHASE_A_DIR" >&2
    exit 1
fi
PHASE_A_CKPT=$(ls -t "$PHASE_A_DIR"/*.pt | head -1)
echo "Phase A checkpoint: $PHASE_A_CKPT"

echo ""
echo "============================================================"
echo "Phase B: fine-tuning on real data (${PHASE_B_EPOCHS} epochs)"
echo "============================================================"
python train.py \
    --train-mode real \
    --init-weights-from "$PHASE_A_CKPT" \
    --num-epochs "$PHASE_B_EPOCHS" \
    --run-name "$RUN_NAME_PHASE_B" \
    --checkpoint-dir "$PHASE_B_DIR"

echo ""
echo "=== Finding best Phase B checkpoint (last saved = best val CER) ==="
shopt -s nullglob
phase_b_files=("$PHASE_B_DIR"/*.pt)
if [ ${#phase_b_files[@]} -eq 0 ]; then
    echo "ERROR: no checkpoint produced in $PHASE_B_DIR" >&2
    exit 1
fi
PHASE_B_CKPT=$(ls -t "$PHASE_B_DIR"/*.pt | head -1)
echo "Phase B checkpoint: $PHASE_B_CKPT"

echo ""
echo "=== Generating support features from final checkpoint ==="
python -m data.generate_support_samples --checkpoint="$PHASE_B_CKPT"

echo "=== Inference (run 1/3) ==="
python inference.py --checkpoint "$PHASE_B_CKPT"

echo "=== Inference (run 2/3) ==="
python inference.py --checkpoint "$PHASE_B_CKPT"

echo "=== Inference (run 3/3) ==="
python inference.py --checkpoint "$PHASE_B_CKPT"

echo ""
echo "=== Pipeline complete ==="
echo "Final checkpoint: $PHASE_B_CKPT"