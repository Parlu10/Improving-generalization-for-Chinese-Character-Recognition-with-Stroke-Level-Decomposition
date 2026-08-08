import pickle

from data.generate_support_samples import render_char
from datasets.pickle_utils import load_samples
from datasets.stroke_dataset import build_char2stroke, filter_valid_samples

SIMSUN_PATH = "data/simsun.ttf"
SIMFANG_PATH = "data/simfang.ttf"
OUTPUT_FILE = "data/synthetic_samples.pkl"

def build_synthetic_samples(train_chars, char2stroke, fonts, render_canvas_size=64):
    synthetic_chars = sorted(set(train_chars) & set(char2stroke.keys()))

    assert synthetic_chars, "No valid characters for synthetic rendering"

    samples = []
    for char in synthetic_chars:
        for font_name, font_path in fonts.items():
            img = render_char(char, font_path, img_size=render_canvas_size)
            samples.append({"image": img, "tag_code": char})
    return samples

def main():
    samples = load_samples()
    char2stroke = build_char2stroke(samples)
    samples = filter_valid_samples(samples, char2stroke)

    fonts = {"simsun": SIMSUN_PATH, "simfang": SIMFANG_PATH}
    train_chars = [s["tag_code"] for s in samples]
    syn_samples = build_synthetic_samples(train_chars, char2stroke, fonts)

    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(syn_samples, f)

if __name__ == "__main__":
    main()