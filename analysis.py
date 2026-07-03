import os
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt


CSV_FILE = "results/predictions20260702_175346.csv"
OUT_DIR = "analysis_results"

os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------
# Utility
# ---------------------------------------------------------

def edit_distance(a, b):
    a = list(map(int, a.split()))
    b = list(map(int, b.split()))

    m = len(a)
    n = len(b)

    dp = [[0]*(n+1) for _ in range(m+1)]

    for i in range(m+1):
        dp[i][0] = i

    for j in range(n+1):
        dp[0][j] = j

    for i in range(1, m+1):
        ai = a[i-1]
        for j in range(1, n+1):
            cost = 0 if ai == b[j-1] else 1

            dp[i][j] = min(
                dp[i-1][j] + 1,
                dp[i][j-1] + 1,
                dp[i-1][j-1] + cost
            )

    return dp[m][n]


# ---------------------------------------------------------
# Load
# ---------------------------------------------------------

df = pd.read_csv(CSV_FILE)

print("Samples:", len(df))

# ---------------------------------------------------------
# Edit distance
# ---------------------------------------------------------

print("Computing edit distances...")

df["edit_distance"] = [
    edit_distance(gt, pred)
    for gt, pred in zip(df.gt_seq, df.pred_seq)
]

# ---------------------------------------------------------
# 1 Accuracy vs ambiguity
# ---------------------------------------------------------

amb = (
    df.groupby("candidate_count")["correct"]
      .agg(["mean", "count"])
      .reset_index()
)

amb.rename(columns={"mean": "accuracy"}, inplace=True)

amb.to_csv(
    os.path.join(OUT_DIR, "accuracy_vs_candidate_count.csv"),
    index=False
)

plt.figure(figsize=(8,4))
plt.plot(
    amb["candidate_count"],
    amb["accuracy"],
    marker="o"
)
plt.xlabel("Candidate count")
plt.ylabel("Accuracy")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(
    OUT_DIR,
    "accuracy_vs_candidate_count.png"
))
plt.close()

# ---------------------------------------------------------
# 2 Prediction length error
# ---------------------------------------------------------

df["length_error"] = df.pred_len - df.gt_len

length_stats = (
    df["length_error"]
      .value_counts()
      .sort_index()
)

length_stats.to_csv(
    os.path.join(
        OUT_DIR,
        "length_error_distribution.csv"
    )
)

plt.figure(figsize=(8,4))
length_stats.plot.bar()
plt.xlabel("Prediction length - GT length")
plt.ylabel("Samples")
plt.tight_layout()
plt.savefig(os.path.join(
    OUT_DIR,
    "length_error_distribution.png"
))
plt.close()

# ---------------------------------------------------------
# 3 Edit distance histogram
# ---------------------------------------------------------

plt.figure(figsize=(8,4))
df.edit_distance.hist(
    bins=20
)

plt.xlabel("Edit distance")
plt.ylabel("Samples")
plt.tight_layout()
plt.savefig(os.path.join(
    OUT_DIR,
    "edit_distance_histogram.png"
))
plt.close()

# ---------------------------------------------------------
# 4 Mean edit distance vs GT length
# ---------------------------------------------------------

med = (
    df.groupby("gt_len")["edit_distance"]
      .mean()
)

plt.figure(figsize=(8,4))
plt.plot(
    med.index,
    med.values,
    marker="o"
)

plt.xlabel("GT length")
plt.ylabel("Mean edit distance")
plt.grid(True)
plt.tight_layout()

plt.savefig(os.path.join(
    OUT_DIR,
    "edit_distance_vs_length.png"
))

plt.close()

# ---------------------------------------------------------
# 5 Accuracy vs GT length
# ---------------------------------------------------------

acc = df.groupby("gt_len")["correct"].mean()

# Aumentiamo la larghezza del grafico se ci sono molte lunghezze diverse
plt.figure(figsize=(12, 5))

# Stringiamo le barre per lasciare ampio spazio vuoto tra l'una e l'altra
bars = plt.bar(
    acc.index,
    acc.values,
    color="#4e79a7",
    edgecolor="black",
    width=0.4,  # Distanzia le barre aumentando lo spazio vuoto tra di loro
)

# Forziamo Matplotlib a mostrare ESATTAMENTE i numeri di acc.index sull'asse X
plt.gca().set_xticks(acc.index)
plt.gca().set_xticklabels(
    [str(int(x)) for x in acc.index]
)  # Converte in intero così elimina i decimali (.0) sotto le barre

# Scrive il valore dell'accuratezza sopra ogni barra (opzionale, formattato a percentuale o decimale pulito)
for bar in bars:
    height = bar.get_height()
    plt.annotate(
        f"{height:.2f}",  # Mostra l'accuratezza sopra con 2 decimali
        xy=(bar.get_x() + bar.get_width() / 2, height),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontweight="bold",
        fontsize=8,
    )

plt.xlabel("GT length")
plt.ylabel("Accuracy")

# Gestione dei margini per non appiccicare le barre ai bordi del grafico
plt.xlim(min(acc.index) - 0.8, max(acc.index) + 0.8)
plt.ylim(0, max(acc.values) * 1.1 if max(acc.values) > 0 else 1)

plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()

plt.savefig(os.path.join(OUT_DIR, "accuracy_vs_length.png"))
plt.close()

# ---------------------------------------------------------
# Token accuracy by sequence position
# ---------------------------------------------------------

from collections import defaultdict

correct_at_pos = defaultdict(int)
total_at_pos = defaultdict(int)

for _, row in df.iterrows():

    gt = list(map(int, row["gt_seq"].split()))
    pred = list(map(int, row["pred_seq"].split()))

    for pos in range(len(gt)):

        total_at_pos[pos] += 1

        if pos < len(pred) and pred[pos] == gt[pos]:
            correct_at_pos[pos] += 1

positions = []
accuracies = []

for pos in sorted(total_at_pos.keys()):

    positions.append(pos + 1)      # posizione 1-based

    accuracies.append(
        correct_at_pos[pos] / total_at_pos[pos]
    )

token_accuracy = pd.DataFrame({
    "position": positions,
    "accuracy": accuracies,
    "samples": [total_at_pos[p] for p in sorted(total_at_pos.keys())]
})

token_accuracy.to_csv(
    os.path.join(
        OUT_DIR,
        "token_accuracy_by_position.csv"
    ),
    index=False
)

plt.figure(figsize=(8,5))

plt.plot(
    token_accuracy["position"],
    token_accuracy["accuracy"],
    marker="o",
    linewidth=2
)

plt.xlabel("Stroke position")

plt.ylabel("Token accuracy")

plt.title("Accuracy by Stroke Position")

plt.ylim(0,1)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUT_DIR,
        "token_accuracy_by_position.png"
    ),
    dpi=300
)

plt.close()

fig, ax1 = plt.subplots(figsize=(8,5))

ax1.plot(
    token_accuracy["position"],
    token_accuracy["accuracy"],
    marker="o",
    label="Accuracy"
)

ax1.set_ylim(0,1)
ax1.set_xlabel("Stroke position")
ax1.set_ylabel("Accuracy")

ax2 = ax1.twinx()

ax2.bar(
    token_accuracy["position"],
    token_accuracy["samples"],
    alpha=0.25,
    width=0.5,
    label="Samples"
)

ax2.set_ylabel("Number of samples")

plt.title("Token Accuracy by Stroke Position")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUT_DIR,
        "token_accuracy_by_position_with_samples.png"
    ),
    dpi=300
)

# ---------------------------------------------------------
# 7 Character confusions
# ---------------------------------------------------------

wrong = df[df.correct == 0]

conf = (
    wrong.groupby(
        ["true_char","pred_char"]
    )
    .size()
    .sort_values(ascending=False)
)

conf.head(100).to_csv(
    os.path.join(
        OUT_DIR,
        "top_character_confusions.csv"
    )
)

# ---------------------------------------------------------
# 9 Perfect sequence but wrong character
# ---------------------------------------------------------

mask = (
    (df.gt_seq == df.rectified_seq) &
    (df.correct == 0)
)

df[mask].to_csv(
    os.path.join(
        OUT_DIR,
        "ambiguous_errors.csv"
    ),
    index=False
)

# ---------------------------------------------------------
# 9b All misclassified samples
# ---------------------------------------------------------

errors = df[df["correct"] == 0].copy()

errors.sort_values(
    by=["candidate_count", "edit_distance"],
    ascending=[False, False],
    inplace=True
)

errors.to_csv(
    os.path.join(
        OUT_DIR,
        "all_errors.csv"
    ),
    index=False
)

# ---------------------------------------------------------
# 10 Distribution of sequence lengths
# ---------------------------------------------------------

gt_counts = (
    df["gt_len"]
    .value_counts()
    .sort_index()
)

pred_counts = (
    df["pred_len"]
    .value_counts()
    .sort_index()
)

lengths = sorted(set(gt_counts.index) | set(pred_counts.index))

gt_values = [gt_counts.get(l, 0) for l in lengths]
pred_values = [pred_counts.get(l, 0) for l in lengths]

bar_width = 0.4

x = range(len(lengths))

plt.figure(figsize=(10,5))

plt.bar(
    [i - bar_width/2 for i in x],
    gt_values,
    width=bar_width,
    label="Ground Truth"
)

plt.bar(
    [i + bar_width/2 for i in x],
    pred_values,
    width=bar_width,
    label="Prediction"
)

plt.xticks(x, lengths)

plt.xlabel("Sequence length")
plt.ylabel("Number of samples")
plt.title("Distribution of Stroke Sequence Lengths")

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUT_DIR,
        "length_distribution.png"
    ),
    dpi=300
)

plt.close()

# ---------------------------------------------------------
# 11 Character summary
# ---------------------------------------------------------

rows = []

for char, group in df.groupby("true_char"):

    samples = len(group)

    correct_predictions = int(group["correct"].sum())

    accuracy = correct_predictions / samples

    # -------------------------------------------------
    # Carattere predetto più frequentemente
    # (include anche le predizioni corrette)
    # -------------------------------------------------

    pred_counter = group["pred_char"].value_counts()

    most_predicted_char = pred_counter.index[0]
    most_predicted_count = int(pred_counter.iloc[0])

    # -------------------------------------------------
    # Carattere con cui viene confuso più spesso
    # (escludendo le predizioni corrette)
    # -------------------------------------------------

    wrong = group[group["pred_char"] != char]

    if len(wrong) > 0:

        confusion_counter = wrong["pred_char"].value_counts()

        most_confused_char = confusion_counter.index[0]
        most_confused_count = int(confusion_counter.iloc[0])

    else:

        most_confused_char = ""
        most_confused_count = 0

    # -------------------------------------------------
    # Candidate count
    # -------------------------------------------------

    candidate_count = int(group["candidate_count"].mode().iloc[0])

    # -------------------------------------------------
    # Accuracy sui caratteri ambigui
    # -------------------------------------------------

    ambiguous = group[group["candidate_count"] > 1]

    if len(ambiguous) > 0:
        ambiguous_accuracy = ambiguous["correct"].mean()
    else:
        ambiguous_accuracy = 1.0

    # -------------------------------------------------
    # Mean edit distance
    # -------------------------------------------------

    mean_edit_distance = group["edit_distance"].mean()

    stroke_length = int(group["gt_len"].mode().iloc[0])

    rows.append({
        "true_char": char,
        "samples": samples,
        "correct_predictions": correct_predictions,
        "accuracy": accuracy,
        "stroke_length": stroke_length,
        "most_predicted_char": most_predicted_char,
        "most_predicted_count": most_predicted_count,
        "most_confused_char": most_confused_char,
        "most_confused_count": most_confused_count,
        "candidate_count": candidate_count,
#        "ambiguous_accuracy": ambiguous_accuracy,
        "mean_edit_distance": mean_edit_distance
    })

character_summary = (
    pd.DataFrame(rows)
      .sort_values(
          by=["accuracy", "samples"],
          ascending=[True, False]
      )
)

character_summary.to_csv(
    os.path.join(
        OUT_DIR,
        "character_summary.csv"
    ),
    index=False
)

# ---------------------------------------------------------
# 12 Error analysis
# ---------------------------------------------------------

errors = df[df["correct"] == 0].copy()

def classify_error(row):

    # -----------------------------
    # Disambiguation error
    # -----------------------------
    if row["gt_seq"] == row["pred_seq"]:
        return "Disambiguation", ""

    # -----------------------------
    # Sequence error
    # -----------------------------
    if row["pred_len"] < row["gt_len"]:
        return "Sequence", "Truncation"

    if row["pred_len"] > row["gt_len"]:
        return "Sequence", "Over-generation"

    return "Sequence", "Substitution"


errors[["error_category", "error_type"]] = (
    errors.apply(
        lambda row: pd.Series(classify_error(row)),
        axis=1
    )
)

errors.sort_values(
    by=[
        "error_category",
        "error_type",
        "candidate_count",
        "edit_distance"
    ],
    inplace=True
)

errors.to_csv(
    os.path.join(
        OUT_DIR,
        "all_errors.csv"
    ),
    index=False
)

# ---------------------------------------------------------
# Sequence errors: truncation vs over-generation by GT length
# ---------------------------------------------------------

seq_errors = errors[
    errors["error_category"] == "Sequence"
].copy()

# Consideriamo solo troncamenti e over-generation
seq_errors = seq_errors[
    seq_errors["error_type"].isin(
        ["Truncation", "Over-generation"]
    )
]

stats = (
    seq_errors
    .groupby(["gt_len", "error_type"])
    .size()
    .unstack(fill_value=0)
)

# assicuriamoci che entrambe le colonne esistano
for c in ["Truncation", "Over-generation"]:
    if c not in stats.columns:
        stats[c] = 0

# percentuali
stats_pct = stats.div(stats.sum(axis=1), axis=0) * 100

stats_pct.to_csv(
    os.path.join(
        OUT_DIR,
        "sequence_error_by_length.csv"
    )
)

plt.figure(figsize=(10,5))

plt.bar(
    stats_pct.index,
    stats_pct["Truncation"],
    label="Truncation"
)

plt.bar(
    stats_pct.index,
    stats_pct["Over-generation"],
    bottom=stats_pct["Truncation"],
    label="Over-generation"
)

plt.xlabel("Ground Truth sequence length")
plt.ylabel("Percentage of sequence errors (%)")
plt.title("Sequence error type by stroke sequence length")

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUT_DIR,
        "sequence_error_by_length.png"
    ),
    dpi=300
)

plt.close()

# ---------------------------------------------------------
# Mean predicted length vs GT length
# ---------------------------------------------------------

length_stats = (
    df.groupby("gt_len")["pred_len"]
      .agg(["mean", "std", "count"])
      .reset_index()
)

length_stats.rename(
    columns={
        "mean": "mean_pred_len",
        "std": "std_pred_len"
    },
    inplace=True
)

length_stats.to_csv(
    os.path.join(
        OUT_DIR,
        "prediction_length_statistics.csv"
    ),
    index=False
)

plt.figure(figsize=(8,5))

# comportamento ideale
plt.plot(
    length_stats["gt_len"],
    length_stats["gt_len"],
    "--",
    color="black",
    label="Ideal"
)

# lunghezza media predetta
plt.plot(
    length_stats["gt_len"],
    length_stats["mean_pred_len"],
    marker="o",
    linewidth=2,
    label="Mean prediction length"
)

# deviazione standard
plt.fill_between(
    length_stats["gt_len"],
    length_stats["mean_pred_len"] - length_stats["std_pred_len"],
    length_stats["mean_pred_len"] + length_stats["std_pred_len"],
    alpha=0.2,
    label="±1 std"
)

plt.xlabel("Ground Truth sequence length")
plt.ylabel("Prediction sequence length")

plt.title("Prediction Length vs Ground Truth Length")

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUT_DIR,
        "prediction_length_vs_gt_length.png"
    ),
    dpi=300
)

plt.close()

# ---------------------------------------------------------
# Error summary plots
# ---------------------------------------------------------

# -----------------------------
# Main error categories
# -----------------------------

category_summary = (
    errors["error_category"]
    .value_counts()
)

plt.figure(figsize=(6,5))

plt.bar(
    category_summary.index,
    category_summary.values
)

for i, v in enumerate(category_summary.values):
    plt.text(
        i,
        v,
        f"{100*v/category_summary.sum():.1f}%",
        ha="center",
        va="bottom"
    )

plt.ylabel("Number of errors")
plt.title("Distribution of Error Categories")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUT_DIR,
        "error_category_summary.png"
    ),
    dpi=300
)

plt.close()


# -----------------------------
# Sequence error types
# -----------------------------

sequence_summary = (
    errors[
        errors["error_category"] == "Sequence"
    ]["error_type"]
    .value_counts()
)

plt.figure(figsize=(7,5))

plt.bar(
    sequence_summary.index,
    sequence_summary.values
)

for i, v in enumerate(sequence_summary.values):
    plt.text(
        i,
        v,
        f"{100*v/sequence_summary.sum():.1f}%",
        ha="center",
        va="bottom"
    )

plt.ylabel("Number of errors")
plt.title("Distribution of Sequence Error Types")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUT_DIR,
        "sequence_error_summary.png"
    ),
    dpi=300
)

plt.close()

# ---------------------------------------------------------
# 12 Summary
# ---------------------------------------------------------

with open(
    os.path.join(
        OUT_DIR,
        "summary.txt"
    ),
    "w",
    encoding="utf8"
) as f:

    f.write(f"Samples: {len(df)}\n")
    f.write(f"Accuracy: {df.correct.mean():.4f}\n")
    f.write(f"Mean edit distance: {df.edit_distance.mean():.4f}\n")
    f.write(f"Mean GT length: {df.gt_len.mean():.2f}\n")
    f.write(f"Mean prediction length: {df.pred_len.mean():.2f}\n")
    f.write(f"Mean candidate count: {df.candidate_count.mean():.2f}\n")

print("Done.")