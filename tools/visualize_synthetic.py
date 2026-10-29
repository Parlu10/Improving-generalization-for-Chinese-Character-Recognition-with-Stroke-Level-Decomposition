"""Preview rendered characters through the synthetic augmentation pipeline.

Usage:
    python tools/visualize_synthetic.py --chars 日 目 田 由 --samples 4
    python -m tools.visualize_synthetic --chars 日 目 --no-show
"""

import argparse
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
import numpy as np
import torch
from fontTools.ttLib import TTFont
from PIL import Image

from data.generate_support_samples import render_char
from datasets.stroke_dataset import load_stroke_file
from datasets.transforms import ResizeWithPadding
from utils.load_config import load_config


DEFAULT_CHARS = ["日", "目", "田", "由", "未", "末"]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Renderizza caratteri con tutti i font di config e mostra originale + "
            "augmentazioni della pipeline sintetica."
        )
    )
    parser.add_argument(
        "--chars",
        nargs="+",
        default=DEFAULT_CHARS,
        help="Caratteri da visualizzare.",
    )
    parser.add_argument(
        "--fonts",
        nargs="+",
        default=None,
        help="Nomi dei font (chiavi di synthetic.fonts). Default: tutti.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=4,
        help="Numero di augmentazioni per riga.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed delle augmentazioni.")
    parser.add_argument(
        "--img-size",
        type=int,
        default=None,
        help="Output size del transform. Default: data.img_size.",
    )
    parser.add_argument(
        "--canvas-size",
        type=int,
        default=None,
        help="Canvas di rendering. Default: synthetic.render_canvas_size.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="results/synthetic_preview.png",
        help="Percorso del PNG di output.",
    )
    parser.add_argument("--dpi", type=int, default=150, help="DPI del PNG.")
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Salva solo il PNG senza aprire la finestra.",
    )
    args = parser.parse_args()

    if args.samples < 0:
        parser.error("--samples deve essere >= 0")
    if args.dpi <= 0:
        parser.error("--dpi deve essere > 0")

    return args


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_font_map(cfg_model, selected):
    synthetic = getattr(cfg_model, "synthetic", None)
    fonts = getattr(synthetic, "fonts", None) if synthetic is not None else None
    if fonts is None:
        raise SystemExit("synthetic.fonts non trovato in configs/model.yaml")

    font_map = vars(fonts)
    if selected:
        missing = [name for name in selected if name not in font_map]
        if missing:
            raise SystemExit(
                f"Font non trovati: {missing}. Disponibili: {list(font_map)}"
            )
        font_map = {name: font_map[name] for name in selected}

    return {name: resolve_path(path) for name, path in font_map.items()}


def font_coverage(font_path):
    try:
        font = TTFont(str(font_path), lazy=True, fontNumber=0)
        try:
            cmap = font.getBestCmap()
        finally:
            font.close()
        return set(cmap) if cmap else set()
    except Exception as exc:
        print(f"Warning: impossibile leggere {font_path}: {exc}")
        return set()


def row_label(char, font_name, stroke_map):
    label = f"{font_name}  U+{ord(char):04X}"
    if char in stroke_map:
        label += f"  ({len(stroke_map[char])} stroke)"
    return label


def render_char_image(char, font_path, canvas_size):
    array = render_char(char, str(font_path), img_size=canvas_size)
    return Image.fromarray(array).convert("L")


def apply_transform(transform, image, seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return transform(image)


def tensor_to_uint8(tensor):
    tensor = tensor.detach().cpu().float()
    if tensor.ndim == 4:
        tensor = tensor[0]
    if tensor.shape[0] == 3:
        tensor = tensor.mean(dim=0)
    else:
        tensor = tensor[0]
    tensor = (tensor * 0.5 + 0.5).clamp(0.0, 1.0)
    return (tensor.numpy() * 255.0).round().astype(np.uint8)


def build_rows(chars, font_map, coverage, stroke_map, canvas_size, transform, samples, seed):
    rows = []
    seed_counter = 0

    for char in chars:
        for font_name, font_path in font_map.items():
            covered = ord(char) in coverage[font_name]
            row = {
                "char": char,
                "font_name": font_name,
                "covered": covered,
                "original": None,
                "augmented": [],
                "label": row_label(char, font_name, stroke_map),
            }

            if covered:
                original = render_char_image(char, font_path, canvas_size)
                row["original"] = np.asarray(original)

                augmented = []
                for _ in range(samples):
                    seed_counter += 1
                    tensor = apply_transform(transform, original, seed + seed_counter)
                    augmented.append(tensor_to_uint8(tensor))
                row["augmented"] = augmented

            rows.append(row)

    return rows


def plot_rows(plt, rows, samples, dpi, out_path):
    display_rows = []
    previous_char = None
    for row in rows:
        if previous_char is not None and row["char"] != previous_char:
            display_rows.append(None)
        display_rows.append(row)
        previous_char = row["char"]

    ncols = samples + 1
    data_count = sum(1 for row in display_rows if row is not None)
    spacer_count = len(display_rows) - data_count

    cell = 1.15
    width = ncols * cell + 2.4
    height = (data_count + spacer_count * 0.2) * cell + 0.9

    fig = plt.figure(figsize=(max(6.0, width), max(3.0, height)), dpi=dpi)
    height_ratios = [1.0 if row is not None else 0.2 for row in display_rows]
    grid = fig.add_gridspec(
        len(display_rows),
        ncols,
        height_ratios=height_ratios,
        hspace=0.12,
        wspace=0.06,
    )

    first_data_row = next(
        (index for index, row in enumerate(display_rows) if row is not None),
        None,
    )

    for r, row in enumerate(display_rows):
        if row is None:
            ax = fig.add_subplot(grid[r, :])
            ax.set_axis_off()
            continue

        for c in range(ncols):
            ax = fig.add_subplot(grid[r, c])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_frame_on(False)

            if c == 0:
                ax.set_ylabel(
                    row["label"],
                    rotation=0,
                    ha="right",
                    va="center",
                    fontsize=9,
                    labelpad=12,
                )

            if r == first_data_row:
                ax.set_title("originale" if c == 0 else f"aug {c}", fontsize=9)

            if not row["covered"]:
                if c == 0:
                    ax.text(
                        0.5,
                        0.5,
                        "n/a",
                        ha="center",
                        va="center",
                        fontsize=9,
                        color="0.55",
                        transform=ax.transAxes,
                    )
                continue

            array = row["original"] if c == 0 else row["augmented"][c - 1]
            ax.imshow(
                array,
                cmap="gray",
                vmin=0,
                vmax=255,
                interpolation="nearest",
                aspect="equal",
            )

    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")

    return fig, out_path


def main():
    args = parse_args()

    if args.no_show:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    cfg_data = load_config(PROJECT_ROOT / "configs" / "data.yaml")
    cfg_model = load_config(PROJECT_ROOT / "configs" / "model.yaml")

    synthetic = getattr(cfg_model, "synthetic", None)
    if synthetic is None:
        raise SystemExit("synthetic mancante in configs/model.yaml")

    font_map = load_font_map(cfg_model, args.fonts)

    img_size = (
        args.img_size if args.img_size is not None else cfg_data.data.img_size
    )
    canvas_size = (
        args.canvas_size
        if args.canvas_size is not None
        else getattr(synthetic, "render_canvas_size", img_size)
    )

    coverage = {name: font_coverage(path) for name, path in font_map.items()}

    stroke_map = {}
    stroke_file = getattr(synthetic, "extra_stroke_file", None)
    if stroke_file:
        stroke_path = resolve_path(stroke_file)
        if stroke_path.exists():
            stroke_map = load_stroke_file(str(stroke_path))
        else:
            print(f"Warning: stroke file non trovato: {stroke_path}")

    transform = ResizeWithPadding.get_synthetic_transform(img_size=img_size)

    rows = build_rows(
        args.chars,
        font_map,
        coverage,
        stroke_map,
        canvas_size,
        transform,
        args.samples,
        args.seed,
    )

    fig, out_path = plot_rows(plt, rows, args.samples, args.dpi, args.out)

    missing = sorted(
        f"{row['char']} ({row['font_name']})"
        for row in rows
        if not row["covered"]
    )

    print(f"Font        : {', '.join(font_map)}")
    print(f"Righe       : {len(rows)}")
    print(f"Augment     : {args.samples}")
    print(f"Canvas size : {canvas_size}")
    print(f"Img size    : {img_size}")
    if missing:
        print(f"Glifi assenti ({len(missing)}): {', '.join(missing)}")
    print(f"Salvato     : {out_path}")

    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
