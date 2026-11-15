import lmdb
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from collections import Counter

from pickle_utils import save_samples

#NOTE: Requires PrintedCZS dataset to work.

def read_multiple_lmdb(lmdb_paths, resize_to=None):
    all_samples = []

    for path in lmdb_paths:
        print(f"Reading: {path}...")
        samples = read_lmdb(path, resize_to)
        all_samples.extend(samples)

    return all_samples


def read_lmdb(lmdb_path, resize_to=None):
    """
    Reads an LMDB dataset and returns a list of samples in the format:

    {
        "tag_code": str,
        "width": int,
        "height": int,
        "image": np.ndarray
    }
    """

    env = lmdb.open(
        lmdb_path,
        readonly=True,
        lock=False,
        readahead=False,
        meminit=False
    )

    samples = []

    with env.begin() as txn:

        n_samples = int(txn.get(b"num-samples"))

        for i in range(1, n_samples + 1):

            img_key = f"image-{i:09d}".encode()
            label_key = f"label-{i:09d}".encode()

            img_bytes = txn.get(img_key)
            tag_code = txn.get(label_key).decode("utf-8")

            image = cv2.imdecode(
                np.frombuffer(img_bytes, np.uint8),
                cv2.IMREAD_GRAYSCALE
            )

            if resize_to is not None:
                image = cv2.resize(
                    image,
                    (resize_to, resize_to),
                    interpolation=cv2.INTER_AREA
                )

            height, width = image.shape

            samples.append({
                "tag_code": tag_code,
                "width": width,
                "height": height,
                "image": image
            })

    return samples


def find_distributions(samples):
    """Computes the frequency of each character."""
    return Counter(sample["tag_code"] for sample in samples)


def set_chinese_font():
    """Automatically sets an available CJK font on the system."""

    preferred_fonts = [
        'Microsoft YaHei',
        'SimHei',
        'PingFang SC',
        'Noto Sans CJK SC',
        'Noto Serif CJK JP',
        'WenQuanYi Zen Hei'
    ]

    available_fonts = {f.name for f in fm.fontManager.ttflist}

    for font in preferred_fonts:
        if font in available_fonts:
            plt.rcParams['font.family'] = 'sans-serif'
            plt.rcParams['font.sans-serif'] = [font]
            print(f"Selected font: {font}")
            return

    print("No CJK font found. Using the default font.")

def main():

    set_chinese_font()
    plt.rcParams['axes.unicode_minus'] = False

    lmdb_path = "./data/PrintedCZS/test_1000"

    samples = read_multiple_lmdb([
        "./data/PrintedCZS/train_2755",
        "./data/PrintedCZS/test_1000"
    ])

    print(f"\nTotal number of samples: {len(samples)}")

    if len(samples) > 210:

        sample = samples[210]

        print(f"Example - Tag Code: {sample['tag_code']}")

        plt.figure(figsize=(5, 5))
        plt.title(f"Character: {sample['tag_code']}")
        plt.imshow(sample["image"], cmap="gray")
        plt.axis("off")
        plt.show()

    distribution = find_distributions(samples)

    print("\n--- Top 20 Most Common Characters ---")

    for tag, freq in distribution.most_common(20):
        print(f"Character: {tag} | Occurrences: {freq}")

    print(f"\nNumber of distinct classes: {len(distribution)}")

    rare_chars = [
        c for c, n in distribution.items()
        if n < 5
    ]

    print(f"Number of rare characters (fewer than 5 occurrences): {len(rare_chars)}")

    save_samples(samples, "printed_samples.pkl")


if __name__ == "__main__":
    main()