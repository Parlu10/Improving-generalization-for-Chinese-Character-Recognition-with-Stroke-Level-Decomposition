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

The standard flow requires `data/samples_data.pkl` (~8 GB, handwritten dataset built
from HWDB1.0 parts 1-3 and Gnt1.1 parts 1-2). To regenerate it from the raw `.gnt`
files (must be run from inside `datasets/`, see the module docstring; it overwrites
the existing pickle):

```bash
cd datasets && python hwdb_loader.py
```

The stroke decomposition file `data/decompose-stroke-3755.txt` and the train/val/test
split `data/class_split.pt` are already in the repository; if `class_split.pt` is missing
it is regenerated on the first training run.

### Competition dataset (test only)

`data/competition-gnt/` (CASIA competition, 60 `.gnt` files, 224k samples, 3755 classes)
is converted into an additional pickle, without replacing the existing datasets:

```bash
python -m datasets.competition_loader
```

This writes `data/competition_samples.pkl` (~1.4 GB, same schema as `samples_data.pkl`).
It is meant for test-time evaluation only: it contains different writers on the same
classes, all covered by the stroke decomposition file. Evaluate a checkpoint on it with:

```bash
python inference.py --checkpoint experimentN_epochX.pt --samples competition_samples.pkl
```

The test set is still filtered by the zero-shot `test_chars` of the split in
`data/class_split.pt`. The GNT parsing shared by both loaders lives in
`datasets/gnt_parser.py`.

### Synthetic pretraining pool

`data/synthetic_wide.pkl` is the pool of synthetic font-rendered samples used by
`--train-mode synthetic`. It is built from the extended charset
`data/decompose-stroke-27533.txt` (each character rendered with the fonts configured
in `configs/model.yaml`) and excludes the evaluation classes, so that pretraining
stays zero-shot:

```bash
python -m datasets.generate_synthetic_samples --split-mode paper
```

- `--split-mode paper`: excludes the last 1000 classes of the canonical 3755 charset
  (the paper test set). The pool is the same for every m, because the test set does
  not depend on m. Result: 26,188 classes, ~98k samples (~0.4 GB).
- `--split-mode random` (default): excludes the val/test classes of the random split
  stored in `data/class_split.pt`.
- Characters with stroke sequences longer than `max_stroke_len` are dropped; the
  script asserts that no pool class leaks into the excluded set.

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
