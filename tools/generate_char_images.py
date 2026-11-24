"""Genera due immagini 64x64 di un carattere: handwritten (da .gnt) e sintetico (SimSun).

Usage:
    python -m tools.generate_char_images 日
    python -m tools.generate_char_images 日 --font simfang
"""

import argparse
import struct
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SIZE = 64
OUT_DIR = ROOT / "results"
GNT_DIRS = [
    ROOT / "data/HWDB1.0part1",
    ROOT / "data/HWDB1.0part2",
    ROOT / "data/HWDB1.0part3",
]
FONTS = {
    "simsun": ROOT / "data/simsun.ttf",
    "simfang": ROOT / "data/simfang.ttf",
    "yahei": ROOT / "data/msyh.ttc",
    "wenkai": ROOT / "data/lxgw-wenkai-gb.ttf",
}


def fit(image, margin=0.0):
    target = round(SIZE * (1 - 2 * margin))
    scale = target / max(image.size)
    new_size = tuple(max(1, round(side * scale)) for side in image.size)
    image = image.resize(new_size, Image.LANCZOS)
    out = Image.new("L", (SIZE, SIZE), 255)
    out.paste(image, ((SIZE - new_size[0]) // 2, (SIZE - new_size[1]) // 2))
    return out


def find_handwritten(char):
    for directory in GNT_DIRS:
        for path in sorted(directory.glob("*.gnt")):
            with open(path, "rb") as f:
                while header := f.read(10):
                    if len(header) < 10:
                        break
                    _, tag, width, height = struct.unpack("<I2sHH", header)
                    count = width * height
                    if tag.decode("gbk") == char:
                        return Image.frombytes("L", (width, height), f.read(count))
                    f.seek(count, 1)
    raise SystemExit(f"Nessun campione handwritten per {char!r} nei file .gnt")


def render(char, font_path):
    work = SIZE * 4
    canvas = Image.new("L", (work * 3, work * 3), 255)
    ImageDraw.Draw(canvas).text(
        (work, work), char, font=ImageFont.truetype(str(font_path), work), fill=0
    )
    bbox = canvas.point(lambda p: 255 if p < 250 else 0).getbbox()
    if bbox is None:
        raise SystemExit(f"Il font {font_path.name} non contiene {char!r}")
    return fit(canvas.crop(bbox), margin=0.05)


def main():
    parser = argparse.ArgumentParser(description="Genera handwritten e sintetico di un carattere.")
    parser.add_argument("char", help="Carattere da generare")
    parser.add_argument("--font", default="simsun", help="Font del sintetico (default: simsun)")
    args = parser.parse_args()

    if len(args.char) != 1:
        parser.error("fornire esattamente un carattere")
    if args.font not in FONTS:
        parser.error(f"font sconosciuto: {args.font}. Disponibili: {', '.join(FONTS)}")

    stem = f"U+{ord(args.char):04X}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    handwritten_path = OUT_DIR / f"{stem}_handwritten.png"
    synthetic_path = OUT_DIR / f"{stem}_synthetic.png"

    fit(find_handwritten(args.char)).save(handwritten_path)
    render(args.char, FONTS[args.font]).save(synthetic_path)

    print(f"Handwritten: {handwritten_path}")
    print(f"Sintetico ({args.font}): {synthetic_path}")


if __name__ == "__main__":
    main()
