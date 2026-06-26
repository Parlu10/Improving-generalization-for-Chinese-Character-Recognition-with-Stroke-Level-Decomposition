import csv
import os
import numpy as np
from datetime import datetime
import pandas as pd


def save_inference_summary(
    char_acc,
    rectified_acc,
    raw_seq_acc,
    amb_acc,
    maxlen_hits,
    total,
    pred_lengths,
    gt_lengths,
    mean_edit_distance,
    output_file="inference_summary.csv"
):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    file_exists = os.path.isfile(f"results/{output_file}")

    with open(f"results/{output_file}", "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        if not file_exists:
            writer.writerow([
                "timestamp",
                "char_acc",
                "rectified_acc",
                "raw_seq_acc",
                "amb_acc",
                "maxlen_ratio",
                "avg_pred_len",
                "avg_gt_len",
                "mean_edit_distance"
            ])

        writer.writerow([
            timestamp,
            char_acc,
            rectified_acc,
            raw_seq_acc,
            amb_acc,
            maxlen_hits / total,
            np.mean(pred_lengths),
            np.mean(gt_lengths),
            mean_edit_distance
        ])

def save_length_stats(
    length_stats,
    output_file="stroke_length_stats.csv"
):
    """
    Save character accuracy grouped by stroke-length bucket.

    length_stats example:
    {
        "1-5":   {"correct": 120, "total": 300},
        "6-10":  {"correct": 80,  "total": 500},
        "11-15": {"correct": 20,  "total": 250},
        "16+":   {"correct": 5,   "total": 100},
    }
    """

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    file_exists = os.path.isfile(f"results/{output_file}")

    with open(f"results/{output_file}", "a", newline="", encoding="utf-8") as f:

        writer = csv.writer(f)

        if not file_exists:
            writer.writerow([
                "timestamp",
                "bucket",
                "accuracy",
                "correct",
                "total"
            ])

        for bucket, stats in length_stats.items():

            correct = stats["correct"]
            total = stats["total"]

            accuracy = (
                correct / total
                if total > 0
                else 0.0
            )

            writer.writerow([
                timestamp,
                bucket,
                accuracy,
                correct,
                total
            ])


def save_confusion_matrix(confusion, output_file="stroke_confusion_matrix.csv", normalize=False):

    token_names = [
        "PAD",
        "HOR",
        "VER",
        "LEFT",
        "RIGHT",
        "TURN",
        "EOS"
    ]

    matrix = confusion.astype(float).copy()

    if normalize:
        for i in range(matrix.shape[0]):
            row_sum = matrix[i].sum()

            if row_sum > 0:
                matrix[i] /= row_sum

    df = pd.DataFrame(
        matrix,
        index=token_names,
        columns=token_names
    )

    df.to_csv(f"results/{output_file}")

def save_predictions(prediction_rows, output_file="predictions.csv"):
    df = pd.DataFrame(prediction_rows)
    df.to_csv(f"results/{output_file}", index=False, encoding="utf-8-sig")