import argparse
import csv
import os
import re
from collections import defaultdict
from datetime import datetime

import pandas as pd

from datasets.stroke_dataset import load_stroke_file
from utils.results_logger import save_non_confusable_summary


def build_confusable_chars(stroke_file):
    char2stroke = load_stroke_file(stroke_file)
    groups = defaultdict(list)
    for char, seq in char2stroke.items():
        groups[tuple(seq)].append(char)
    return {c for chars in groups.values() if len(chars) > 1 for c in chars}


def infer_experiment(predictions_path,
                     stats_file="results/stroke_length_stats.csv",
                     tolerance=120):
    match = re.search(r"predictions(\d{8}_\d{6})\.csv$", os.path.basename(predictions_path))
    if not match or not os.path.isfile(stats_file):
        return None

    pred_ts = datetime.strptime(match.group(1), "%Y%m%d_%H%M%S")

    best = None
    with open(stats_file, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                ts = datetime.strptime(row["timestamp"], "%Y-%m-%d %H:%M:%S")
            except (KeyError, ValueError):
                continue
            delta = abs((ts - pred_ts).total_seconds())
            if delta <= tolerance and (best is None or delta < best[0]):
                best = (delta, int(row["experiment"]))

    return best[1] if best else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True,
                        help="CSV prodotto da inference.py (results/predictions*.csv)")
    parser.add_argument("--experiment", type=int, default=None,
                        help="Experiment index (default: dedotto da stroke_length_stats.csv)")
    parser.add_argument("--stroke-file", default="data/decompose-stroke-3755.txt")
    parser.add_argument("--expected-non-c", type=int, default=207675)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--samples", default="")
    parser.add_argument("--split-path", default="")
    args = parser.parse_args()

    df = pd.read_csv(args.predictions, encoding="utf-8-sig")

    confusable = build_confusable_chars(args.stroke_file)

    total = len(df)
    char_correct = int(df["correct"].sum())
    char_acc = char_correct / total if total else 0.0

    mask_c = df["true_char"].isin(confusable)
    non_c = df[~mask_c]
    c_df = df[mask_c]

    n_non_c = len(non_c)
    n_c = len(c_df)

    char_acc_non_c = int(non_c["correct"].sum()) / n_non_c if n_non_c else 0.0
    char_acc_c = int(c_df["correct"].sum()) / n_c if n_c else 0.0

    print(f"Total samples : {total}")
    print(f"CACC full     : {char_acc:.4f}")
    print(f"non-C samples : {n_non_c}")
    print(f"CACC non-C    : {char_acc_non_c:.4f}")
    print(f"C samples     : {n_c}")
    print(f"CACC C        : {char_acc_c:.4f}")

    if n_non_c != args.expected_non_c:
        print(f"ATTENZIONE: attesi {args.expected_non_c} campioni non-C, trovati {n_non_c}")

    experiment = args.experiment
    if experiment is None:
        experiment = infer_experiment(args.predictions)
        if experiment is None:
            print("ATTENZIONE: impossibile dedurre 'experiment' da stroke_length_stats.csv")
            experiment = ""

    save_non_confusable_summary(
        experiment=experiment,
        checkpoint=args.checkpoint,
        samples=args.samples,
        split_path=args.split_path,
        total=total,
        char_acc=char_acc,
        n_non_c=n_non_c,
        char_acc_non_c=char_acc_non_c,
        n_c=n_c,
        char_acc_c=char_acc_c
    )

    print("Saved to results/non_confusable_summary.csv")


if __name__ == "__main__":
    main()
