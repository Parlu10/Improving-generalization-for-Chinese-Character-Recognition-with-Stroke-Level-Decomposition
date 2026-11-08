import pickle

from fontTools.ttLib import TTFont

from data.generate_support_samples import render_char
from datasets.stroke_dataset import load_stroke_file
from utils.load_config import load_config
from utils.split import load_split, get_split_path

SIMSUN_PATH = "data/simsun.ttf"
SIMFANG_PATH = "data/simfang.ttf"
OUTPUT_FILE = "data/synthetic_samples.pkl"

def font_coverage(font_path):
    font = TTFont(font_path, lazy=True, fontNumber=0)
    codepoints = set(font.getBestCmap().keys())
    font.close()
    return codepoints

def synthetic_charset(stroke_file, val_chars, test_chars, max_stroke_len, fonts):
    """
    Charset del pool sintetico da un decompose-stroke-*.txt.

    Regole:
    - esclude i caratteri di val e test (no leakage)
    - esclude le stroke piu' lunghe di max_stroke_len (= decoder.max_len - 1)
    - esclude i caratteri che nessun font sa renderizzare
    """
    strokes = load_stroke_file(stroke_file)
    excluded = set(val_chars) | set(test_chars)
    coverage = {name: font_coverage(path) for name, path in fonts.items()}

    charset = []
    dropped_split = 0
    dropped_length = 0
    dropped_font = 0

    for char, seq in strokes.items():
        if char in excluded:
            dropped_split += 1
        elif len(seq) > max_stroke_len:
            dropped_length += 1
        elif not any(ord(char) in cps for cps in coverage.values()):
            dropped_font += 1
        else:
            charset.append(char)

    charset.sort()

    print(f"Charset {stroke_file}: {len(strokes)} chars")
    print(f"  dropped (val/test split): {dropped_split}")
    print(f"  dropped (stroke len > {max_stroke_len}): {dropped_length}")
    print(f"  dropped (no font coverage): {dropped_font}")
    print(f"  synthetic charset: {len(charset)} chars")

    return charset

def build_synthetic_samples(charset, char2stroke, fonts, render_canvas_size=64):
    """
    Renderizza ogni carattere di `charset` con ogni font.

    - charset deve gia' passare da synthetic_charset (split/len/font filters)
    - le coppie (char, font) senza glifo vengono saltate
    """
    charset = sorted(set(charset))

    assert charset, "No valid characters for synthetic rendering"

    missing_stroke = [c for c in charset if c not in char2stroke]
    assert not missing_stroke, (
        f"{len(missing_stroke)} charset chars missing from char2stroke, "
        f"first: {missing_stroke[:5]}"
    )

    coverage = {name: font_coverage(path) for name, path in fonts.items()}

    samples = []
    skipped_pairs = 0
    rendered_chars = set()

    for char in charset:
        for font_name, font_path in fonts.items():
            if ord(char) not in coverage[font_name]:
                skipped_pairs += 1
                continue
            img = render_char(char, font_path, img_size=render_canvas_size)
            samples.append({"image": img, "tag_code": char})
            rendered_chars.add(char)

    unrendered = [c for c in charset if c not in rendered_chars]
    assert not unrendered, (
        f"{len(unrendered)} chars not rendered by any font, first: {unrendered[:5]}"
    )

    print(f"Rendered {len(samples)} samples | {len(charset)} chars | "
          f"skipped (no glyph) pairs: {skipped_pairs}")

    return samples

def main():
    cfg_data = load_config("configs/data.yaml")
    cfg_model = load_config("configs/model.yaml")
    syn = cfg_model.synthetic

    if not syn.extra_stroke_file:
        raise SystemExit("synthetic.extra_stroke_file not set in configs/model.yaml")

    fonts = vars(syn.fonts)

    train_chars, val_chars, test_chars = load_split(get_split_path(cfg_data))

    charset = synthetic_charset(
        syn.extra_stroke_file,
        val_chars,
        test_chars,
        syn.max_stroke_len,
        fonts,
    )

    missing_train = sorted(set(train_chars) - set(charset))
    if missing_train:
        print(f"WARNING: {len(missing_train)} train chars missing from charset, "
              f"first: {missing_train[:5]}")

    char2stroke = load_stroke_file(syn.extra_stroke_file)
    syn_samples = build_synthetic_samples(charset, char2stroke, fonts, syn.render_canvas_size)

    out_file = syn.prebuilt_file or OUTPUT_FILE
    with open(out_file, "wb") as f:
        pickle.dump(syn_samples, f)

    pool_chars = set(s["tag_code"] for s in syn_samples)
    assert pool_chars.isdisjoint(val_chars), "Leakage: synthetic characters in val_chars"
    assert pool_chars.isdisjoint(test_chars), "Leakage: synthetic characters in test_chars"

    print(f"Saved {len(syn_samples)} samples | {len(pool_chars)} chars -> {out_file}")

if __name__ == "__main__":
    main()