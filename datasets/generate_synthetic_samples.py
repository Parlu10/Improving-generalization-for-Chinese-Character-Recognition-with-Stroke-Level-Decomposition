import argparse
import pickle

from fontTools.ttLib import TTFont

from data.generate_support_samples import render_char
from datasets.stroke_dataset import load_stroke_file
from utils.load_config import load_config
from utils.split import load_split, get_split_path, split_by_class_paper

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
    Charset of the synthetic pool, from a decompose-stroke-*.txt file.

    Rules:
    - exclude val and test characters (no leakage)
    - exclude strokes longer than max_stroke_len (= decoder.max_len - 1)
    - exclude characters that no font can render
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
    Render every character of `charset` with every font.

    - charset must already pass synthetic_charset (split/len/font filters)
    - (char, font) pairs without a glyph are skipped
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-mode", type=str, default="random",
                        choices=["random", "paper"],
                        help="Classes excluded from the pool: val/test of the "
                             "random split (random) or the paper test classes (paper)")
    args = parser.parse_args()

    cfg_data = load_config("configs/data.yaml")
    cfg_model = load_config("configs/model.yaml")
    syn = cfg_model.synthetic

    if not syn.extra_stroke_file:
        raise SystemExit("synthetic.extra_stroke_file not set in configs/model.yaml")

    fonts = vars(syn.fonts)

    # In paper mode the only excluded classes are the last `test_size` ones of
    # the canonical 3755 charset: the pool is the same for every m (the test
    # set does not depend on m), so no --split-m is needed. val_ratio=0 keeps
    # the on-disk pool complete: the held-out validation split happens at
    # training time (build_synthetic_pool filters the val classes at runtime).
    if args.split_mode == "paper":
        train_chars, val_chars, test_chars = split_by_class_paper(
            m=getattr(cfg_data.split.paper, "m", 1000),
            test_size=cfg_data.split.paper.test_size,
            val_ratio=0,
        )
    else:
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