import os
import pickle
import bz2


def build_char2stroke(
    samples_filename="samples_data.pkl.bz2",
    stroke_filename="decompose-stroke-3755.txt"
):

    base_path = os.path.dirname(os.path.abspath(__file__))

    # -------------------------
    # 1. Carica samples HWDB
    # -------------------------
    samples_path = os.path.join(base_path, '..', 'data', samples_filename)

    with bz2.open(samples_path, 'rb') as f:
        samples = pickle.load(f)

    hwdb_chars = set(sample["tag_code"] for sample in samples)

    # -------------------------
    # 2. Carica file stroke
    # -------------------------
    stroke_path = os.path.join(base_path, '..', 'data', stroke_filename)

    char2stroke_full = {}

    with open(stroke_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            char, stroke_str = line.split('|')
            char = char.strip()
            stroke_str = stroke_str.strip()

            stroke_seq = [int(s) for s in stroke_str]
            char2stroke_full[char] = stroke_seq

    # -------------------------
    # 3. Intersezione
    # -------------------------
    char2stroke = {}
    missing = []

    for char in hwdb_chars:
        if char in char2stroke_full:
            char2stroke[char] = char2stroke_full[char]
        else:
            missing.append(char)

    # -------------------------
    # 4. Validazioni
    # -------------------------
    for c, seq in char2stroke.items():
        if len(seq) == 0:
            raise ValueError(f"Stroke vuota per carattere {c}")

        for s in seq:
            if not (1 <= s <= 5):
                raise ValueError(f"Stroke non valida {s} per carattere {c}")

    lengths = [len(seq) for seq in char2stroke.values()]

    print("Totale sample:", len(samples))
    print("Classi HWDB:", len(hwdb_chars))
    print("Caratteri nel file stroke:", len(char2stroke_full))
    print("Caratteri validi:", len(char2stroke))
    print("Caratteri senza stroke:", len(missing))
    print("Lunghezza stroke min:", min(lengths))
    print("Lunghezza stroke max:", max(lengths))

    return char2stroke

sample = build_char2stroke()