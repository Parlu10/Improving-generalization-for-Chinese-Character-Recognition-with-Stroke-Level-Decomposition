# Thesis — Zero-Shot Chinese Character Recognition with Stroke-Level Decomposition

Implementation of the paper *"Zero-Shot Chinese Character Recognition with Stroke-Level
Decomposition"*. The model recognizes unseen Chinese characters by decomposing them into
stroke sequences drawn from 5 stroke types (HOR, VER, LEFT, RIGHT, TURN), using a CNN
encoder (`Image2FeatureEncoder`) and a Transformer decoder (`FeatureToStrokeDecoder`).

## Setup

Python 3.12 (tested). Create a virtual environment and install dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Data

The standard flow requires `data/samples_data.pkl` (~8 GB, handwritten HWDB dataset).
The stroke decomposition file `data/decompose-stroke-3755.txt` and the train/val/test
split `data/class_split.pt` are already in the repository; if `class_split.pt` is missing
it is regenerated on the first training run.

## Configuration

- `configs/data.yaml` — `img_size`, split ratios and seed (`split_path`)
- `configs/model.yaml` — decoder architecture (d_model, heads, layers, max_len), training
  (epochs, batch size, label_smoothing), optimizer (peak_lr, warmup_steps, weight_decay)
  and the contrastive section (SupCon, disabled by default)

## Standard workflow

### 1. Train

```bash
python train.py
```

- Saves `experimentN_epochX.pt` in the project root (or in `--checkpoint-dir`)
- Logs to `results/training.log` and TensorBoard in `runs/experimentN/`
- Resume training with: `python train.py --resume experimentN_epochX.pt`

### 2. Generate support features (ambiguous-character disambiguation)

```bash
python -m data.generate_support_samples --checkpoint experimentN_epochX.pt
```

Renders ambiguous characters with the fonts `data/simsun.ttf` and `data/simfang.ttf`
and writes `support_features.pkl`.

### 3. Inference

```bash
python inference.py --checkpoint experimentN_epochX.pt
```

Writes to `results/`: `inference_summary.csv`, `stroke_confusion_matrix*.csv`,
`predictions*.csv`, `candidate_analysis*.csv`, `stroke_length_stats.csv`.

### All-in-one

Full pipeline (train + support features + 3 inference runs):

```bash
./run_pipeline.sh
```

Only support features + inference from an existing checkpoint:

```bash
./run_inference.sh --checkpoint experimentN_epochX.pt
```

## Outputs

| Path | Content |
|---|---|
| `*.pt` | Trained checkpoints (~1.1 GB each) |
| `results/` | Inference CSVs and `training.log` |
| `runs/` | TensorBoard logs per experiment |
