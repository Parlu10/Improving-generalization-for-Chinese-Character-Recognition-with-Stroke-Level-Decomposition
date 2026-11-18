import os
import struct
import zlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE_3755 = ROOT / "data/decompose-stroke-3755.txt"
FILE_27533 = ROOT / "data/decompose-stroke-27533.txt"
OUT_DIR = ROOT / "analysis_results/stroke_lengths"
OUT_PNG = OUT_DIR / "length_distribution.png"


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
    groups = defaultdict(list)
    for ch in chars:
        groups[char_to_len[ch]].append(ch)
    return dict(groups)


def print_set(name, chars, groups):
    print(f"=== {name} ===")
    print(f"Totale caratteri: {len(chars)}")
    for length in sorted(groups):
        items = groups[length]
        print(f"{length}: {len(items)}  {''.join(items)}")
    print()


# --- Minimal PNG generation (no external deps) ---

def _png_chunk(tag, data):
    c = tag + data
    return (
        struct.pack(">I", len(data))
        + c
        + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
    )


def save_png(path, width, height, rgb):
    raw = bytearray()
    stride = width * 3
    for y in range(height):
        raw.append(0)  # filter type 0
        start = y * stride
        raw.extend(rgb[start : start + stride])
    png = bytearray(b"\x89PNG\r\n\x1a\n")
    png.extend(_png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)))
    png.extend(_png_chunk(b"IDAT", zlib.compress(bytes(raw), 9)))
    png.extend(_png_chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


class Canvas:
    def __init__(self, w, h, bg=(255, 255, 255)):
        self.w, self.h = w, h
        self.buf = bytearray(bg * (w * h))

    def fill_rect(self, x0, y0, x1, y1, color):
        x0 = max(0, int(x0))
        y0 = max(0, int(y0))
        x1 = min(self.w, int(x1))
        y1 = min(self.h, int(y1))
        if x1 <= x0 or y1 <= y0:
            return
        for y in range(y0, y1):
            row = (y * self.w + x0) * 3
            n = x1 - x0
            self.buf[row : row + n * 3] = bytes(color) * n

    def hline(self, y, x0, x1, color):
        self.fill_rect(x0, y, x1, y + 1, color)

    def vline(self, x, y0, y1, color):
        self.fill_rect(x, y0, x + 1, y1, color)


# 5x7 bitmap font for basic characters (digits, letters, punctuation, space)
_FONT = {
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "a": ["00000", "00000", "01110", "00001", "01111", "10001", "01111"],
    "g": ["00000", "01111", "10001", "10001", "01111", "00001", "01110"],
    "i": ["00100", "00000", "01100", "00100", "00100", "00100", "01110"],
    "u": ["00000", "00000", "10001", "10001", "10001", "10011", "01101"],
    "n": ["00000", "00000", "10110", "11001", "10001", "10001", "10001"],
    "t": ["01000", "01000", "11100", "01000", "01000", "01001", "00110"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    ":": ["00000", "00100", "00100", "00000", "00100", "00100", "00000"],
    ".": ["00000", "00000", "00000", "00000", "00000", "00110", "00110"],
    "/": ["00001", "00010", "00010", "00100", "01000", "01000", "10000"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "e": ["00000", "00000", "01110", "10001", "11111", "10000", "01110"],
    "h": ["10000", "10000", "10110", "11001", "10001", "10001", "10001"],
    "z": ["00000", "00000", "11111", "00010", "00100", "01000", "11111"],
    "c": ["00000", "00000", "01110", "10000", "10000", "10001", "01110"],
    "r": ["00000", "00000", "10110", "11001", "10000", "10000", "10000"],
    "s": ["00000", "00000", "01111", "10000", "01110", "00001", "11110"],
    "o": ["00000", "00000", "01110", "10001", "10001", "10001", "01110"],
    "d": ["00001", "00001", "01111", "10001", "10001", "10011", "01101"],
    "m": ["00000", "00000", "11010", "10101", "10101", "10001", "10001"],
    "b": ["10000", "10000", "10110", "11001", "10001", "10001", "11110"],
    "l": ["01100", "00100", "00100", "00100", "00100", "00100", "01110"],
    "p": ["00000", "00000", "11110", "10001", "11110", "10000", "10000"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
}


def draw_text(canvas, x, y, text, color=(20, 20, 20), scale=1):
    cx = x
    for ch in text:
        glyph = _FONT.get(ch)
        if glyph is None:
            glyph = _FONT.get(ch.upper(), _FONT.get("?", _FONT[" "]))
        for ry, row in enumerate(glyph):
            for rx, bit in enumerate(row):
                if bit == "1":
                    canvas.fill_rect(
                        cx + rx * scale,
                        y + ry * scale,
                        cx + (rx + 1) * scale,
                        y + (ry + 1) * scale,
                        color,
                    )
        cx += (len(glyph[0]) + 1) * scale


def text_width(text, scale=1):
    w = 0
    for ch in text:
        glyph = _FONT.get(ch, _FONT.get(ch.upper(), _FONT[" "]))
        w += (len(glyph[0]) + 1) * scale
    return w


def draw_chart(all_lengths, counts_3755, counts_added, counts_27533, path):
    n = len(all_lengths)
    group_w = 18
    left = 70
    right = 30
    top = 60
    bottom = 70
    plot_w = n * group_w + 20
    plot_h = 420
    width = left + plot_w + right
    height = top + plot_h + bottom

    c = Canvas(width, height)
    max_v = max(counts_27533) if counts_27533 else 1
    # nice y scale
    y_max = max_v
    if y_max == 0:
        y_max = 1

    def y_pos(v):
        return top + plot_h - int(v / y_max * (plot_h - 10))

    # grid + y labels
    grid_lines = 5
    for i in range(grid_lines + 1):
        v = int(y_max * i / grid_lines)
        yy = y_pos(v)
        c.hline(yy, left, left + plot_w, (220, 220, 220))
        label = str(v)
        draw_text(c, left - text_width(label) - 6, yy - 3, label, (60, 60, 60))

    # axes
    base_y = top + plot_h
    c.hline(base_y, left, left + plot_w, (40, 40, 40))
    c.vline(left, top, base_y + 1, (40, 40, 40))

    # bars
    colors = {
        "3755": (66, 133, 244),
        "added": (234, 153, 32),
        "27533": (52, 168, 83),
    }
    bar_w = 4
    for i, (a, b, d) in enumerate(zip(counts_3755, counts_added, counts_27533)):
        gx = left + 10 + i * group_w
        for j, (val, key) in enumerate([(a, "3755"), (b, "added"), (d, "27533")]):
            bx = gx + j * (bar_w + 1)
            by = y_pos(val)
            c.fill_rect(bx, by, bx + bar_w, base_y, colors[key])

    # x labels (lengths)
    for i, length in enumerate(all_lengths):
        gx = left + 10 + i * group_w
        label = str(length)
        draw_text(c, gx, base_y + 6, label, (40, 40, 40))

    # titles/labels
    title = "Distribuzione lunghezze caratteri per insieme"
    draw_text(c, left, 15, title, (10, 10, 10), scale=2)
    draw_text(c, left + plot_w // 2 - 40, height - 20, "Lunghezza (tratti)", (30, 30, 30))

    # legend
    lx = left + plot_w - 210
    ly = top + 10
    items = [("3755", colors["3755"]), ("Aggiunti (27533-3755)", colors["added"]), ("27533", colors["27533"])]
    for name, col in items:
        c.fill_rect(lx, ly, lx + 12, ly + 12, col)
        draw_text(c, lx + 16, ly + 2, name, (30, 30, 30))
        ly += 18

    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_png(path, width, height, c.buf)


def main():
    chars_3755, len_3755 = load(FILE_3755)
    chars_27533, len_27533 = load(FILE_27533)

    set_3755 = set(chars_3755)
    added_chars = [ch for ch in chars_27533 if ch not in set_3755]

    g_3755 = by_length(chars_3755, len_3755)
    g_27533 = by_length(chars_27533, len_27533)
    g_added = by_length(added_chars, len_27533)

    print_set("decompose-stroke-3755", chars_3755, g_3755)
    print_set("decompose-stroke-27533", chars_27533, g_27533)
    print_set("Aggiunti (27533-3755)", added_chars, g_added)

    all_lengths = sorted(set(g_3755) | set(g_27533) | set(g_added))
    counts_3755 = [len(g_3755.get(l, [])) for l in all_lengths]
    counts_added = [len(g_added.get(l, [])) for l in all_lengths]
    counts_27533 = [len(g_27533.get(l, [])) for l in all_lengths]

    draw_chart(all_lengths, counts_3755, counts_added, counts_27533, OUT_PNG)
    print(f"Grafico salvato in: {OUT_PNG}")


if __name__ == "__main__":
    main()
