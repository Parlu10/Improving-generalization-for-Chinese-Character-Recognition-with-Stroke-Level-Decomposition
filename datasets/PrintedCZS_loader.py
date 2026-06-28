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
        print(f"Lettura di: {path}...")
        samples = read_lmdb(path, resize_to)
        all_samples.extend(samples)

    return all_samples


def read_lmdb(lmdb_path, resize_to=None):
    """
    Legge un dataset LMDB e restituisce una lista di sample nel formato:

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
    """Calcola la frequenza di ogni carattere."""
    return Counter(sample["tag_code"] for sample in samples)


def set_chinese_font():
    """Imposta automaticamente un font CJK disponibile nel sistema."""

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
            print(f"Font selezionato: {font}")
            return

    print("Nessun font CJK trovato. Uso font di default.")

def main():

    set_chinese_font()
    plt.rcParams['axes.unicode_minus'] = False

    lmdb_path = "./data/PrintedCZS/test_1000"

    samples = read_multiple_lmdb([
        "./data/PrintedCZS/train_2755",
        "./data/PrintedCZS/test_1000"
    ])

    print(f"\nNumero totale di campioni: {len(samples)}")

    if len(samples) > 210:

        sample = samples[210]

        print(f"Esempio - Tag Code: {sample['tag_code']}")

        plt.figure(figsize=(5, 5))
        plt.title(f"Carattere: {sample['tag_code']}")
        plt.imshow(sample["image"], cmap="gray")
        plt.axis("off")
        plt.show()

    distribution = find_distributions(samples)

    print("\n--- Top 20 Caratteri più comuni ---")

    for tag, freq in distribution.most_common(20):
        print(f"Carattere: {tag} | Occorrenze: {freq}")

    print(f"\nNumero di classi distinte: {len(distribution)}")

    rare_chars = [
        c for c, n in distribution.items()
        if n < 5
    ]

    print(f"Numero di caratteri rari (meno di 5 occorrenze): {len(rare_chars)}")

    save_samples(samples, "printed_samples.pkl")


if __name__ == "__main__":
    main()