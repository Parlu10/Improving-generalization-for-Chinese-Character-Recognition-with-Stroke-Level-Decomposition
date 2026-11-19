from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: render straight to file
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FILE_3755 = ROOT / "data/decompose-stroke-3755.txt"
FILE_27533 = ROOT / "data/decompose-stroke-27533.txt"
OUT_DIR = ROOT / "analysis_results/stroke_lengths"
OUT_PNG = OUT_DIR / "length_distribution.png"
OUT_SVG = OUT_DIR / "length_distribution.svg"  # vector version, always sharp

COLORS = {
    "3755": "#4285F4",
    "added": "#EA9920",
    "27533": "#34A853",
}


def load(path):
    chars = []
    char_to_len = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            ch, seq = line.split(" | ", 1)
            chars.append(ch)
            char_to_len[ch] = len(seq)
    return chars, char_to_len


def by_length(chars, char_to_len):
    """Group characters by their stroke sequence length."""
    groups = defaultdict(list)
    for ch in chars:
        groups[char_to_len[ch]].append(ch)
    return dict(groups)


def mean_length(chars, char_to_len):
    if not chars:
        return 0.0
    return sum(char_to_len[ch] for ch in chars) / len(chars)


def print_set(name, chars, groups, mean):
    print(f"=== {name} ===")
    print(f"Number of characters: {len(chars)} (mean: {mean:.2f})")
    for length in sorted(groups):
        items = groups[length]
        print(f"{length}: {len(items)}  {''.join(items)}")
    print()


def draw_chart(
    all_lengths,
    counts_3755,
    counts_added,
    counts_27533,
    mean_3755,
    mean_added,
    mean_27533,
    path,
):
    """Grouped bar chart of the length distributions, with dashed mean lines."""
    n = len(all_lengths)
    x = np.arange(n)  # one group per length value (categorical positions)
    bar_w = 0.27
    offsets = (-bar_w, 0.0, bar_w)

    series = [
        ("3755", counts_3755, mean_3755, f"3755 (mean {mean_3755:.2f})"),
        ("added", counts_added, mean_added, f"Added (mean {mean_added:.2f})"),
        ("27533", counts_27533, mean_27533, f"27533 (mean {mean_27533:.2f})"),
    ]

    fig, ax = plt.subplots(figsize=(max(10, n * 0.45), 6), dpi=200)

    for (key, counts, mean_v, label), off in zip(series, offsets):
        ax.bar(x + off, counts, width=bar_w, color=COLORS[key], label=label)

        # Place the mean on the categorical axis by interpolating between the
        # length values, then center it on this series' own bar.
        mean_x = np.interp(mean_v, all_lengths, x) + off
        ax.axvline(mean_x, color=COLORS[key], linestyle="--", linewidth=1.2, alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels([str(l) for l in all_lengths], fontsize=18)
    ax.tick_params(axis="y", labelsize=18)
    ax.set_xlabel("Length (strokes)", fontsize=24)
    ax.set_ylabel("Number of characters", fontsize=24)
    ax.set_title("Length distribution", fontsize=28, fontweight="bold", loc="left")

    ax.grid(axis="y", color="#DDDDDD", linewidth=0.8)
    ax.set_axisbelow(True)  # keep the grid behind the bars
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    ax.set_xlim(-0.8, n - 0.2)
    ax.legend(loc="upper right", frameon=True, fontsize=26)

    fig.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(OUT_SVG)
    plt.close(fig)


def main():
    chars_3755, len_3755 = load(FILE_3755)
    chars_27533, len_27533 = load(FILE_27533)

    # Characters present in the large set but not in the 3755 set
    set_3755 = set(chars_3755)
    added_chars = [ch for ch in chars_27533 if ch not in set_3755]

    mean_3755 = mean_length(chars_3755, len_3755)
    mean_added = mean_length(added_chars, len_27533)
    mean_27533 = mean_length(chars_27533, len_27533)

    g_3755 = by_length(chars_3755, len_3755)
    g_27533 = by_length(chars_27533, len_27533)
    g_added = by_length(added_chars, len_27533)

    print_set("decompose-stroke-3755", chars_3755, g_3755, mean_3755)
    print_set("decompose-stroke-27533", chars_27533, g_27533, mean_27533)
    print_set("Added (27533-3755)", added_chars, g_added, mean_added)

    # Common x axis: every length that appears in at least one set
    all_lengths = sorted(set(g_3755) | set(g_27533) | set(g_added))
    counts_3755 = [len(g_3755.get(l, [])) for l in all_lengths]
    counts_added = [len(g_added.get(l, [])) for l in all_lengths]
    counts_27533 = [len(g_27533.get(l, [])) for l in all_lengths]

    draw_chart(
        all_lengths,
        counts_3755,
        counts_added,
        counts_27533,
        mean_3755,
        mean_added,
        mean_27533,
        OUT_PNG,
    )
    print(f"Chart saved to: {OUT_PNG} (and {OUT_SVG})")


if __name__ == "__main__":
    main()
