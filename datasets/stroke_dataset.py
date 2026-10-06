import os
import pickle
import bz2
import torch
from torch.utils.data import Dataset
from PIL import Image

class StrokeDataset(Dataset):
    def __init__(self, samples, char2id, char2stroke, transform=None):
        self.samples = samples
        self.char2id = char2id
        self.char2stroke = char2stroke
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        image_data = sample["image"]          
        char = sample["tag_code"]

        img = Image.fromarray(image_data).convert('L')

        if self.transform:
            image = self.transform(img)
        else:
            image = torch.tensor(image_data, dtype=torch.float32).unsqueeze(0) / 255.0

        stroke_seq = self.char2stroke[char]
        char_id = self.char2id[char]

        return image, torch.tensor(stroke_seq, dtype=torch.long), char_id

def load_stroke_file(path):
    char2stroke_full = {}

    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            char, stroke_str = line.split('|')
            char = char.strip()
            stroke_str = stroke_str.strip()

            stroke_seq = [int(s) for s in stroke_str]
            char2stroke_full[char] = stroke_seq

    return char2stroke_full

def build_char2stroke(
    samples,
    stroke_filename="decompose-stroke-3755.txt"
):
    hwdb_chars = set(sample["tag_code"] for sample in samples)

    base_path = os.path.dirname(os.path.abspath(__file__))
    stroke_path = os.path.join(base_path, '..', 'data', stroke_filename)

    char2stroke_full = load_stroke_file(stroke_path)

    # Intersection
    # Notice that this is conceptually a different operation than the one 
    # it's done in filter_valid_samples
    char2stroke = {}
    missing = []

    for char in hwdb_chars:
        if char in char2stroke_full:
            char2stroke[char] = char2stroke_full[char]
        else:
            missing.append(char)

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

def build_char_id_mapping(char2stroke):

    valid_chars = list(char2stroke.keys())

    #Ordinamento deterministico
    all_chars = sorted(valid_chars)

    char2id = {c: i for i, c in enumerate(all_chars)}
    id2char = {i: c for c, i in char2id.items()}

    for i in range(min(10, len(all_chars))):
        print(i, "->", id2char[i])

    return char2id, id2char

def build_lexicon(char2stroke):
    lexicon = {}

    for char, seq in char2stroke.items():
        key = tuple(seq)  # hashable

        if key not in lexicon:
            lexicon[key] = []

        lexicon[key].append(char)

    return lexicon

def build_confusable_set(lexicon):
    confusable = {}

    for seq, chars in lexicon.items():
        if len(chars) > 1:
            confusable[seq] = chars

    return confusable

def filter_valid_samples(samples, char2stroke):
    return [s for s in samples if s["tag_code"] in char2stroke]

def main():
    #1
    base_path = os.path.dirname(os.path.abspath(__file__))
    samples_path = os.path.join(base_path, '..', 'data', "samples_data.pkl.bz2")
    with bz2.open(samples_path, 'rb') as f:
        samples = pickle.load(f)

    char2strokes = build_char2stroke(samples)

    #2
    char2id, id2char = build_char_id_mapping(char2strokes)

    #3
    valid_samples = [
        sample for sample in samples
        if sample["tag_code"] in char2strokes
    ]

    #4
    dataset = StrokeDataset(valid_samples, char2id, char2strokes)

    #test
    img, stroke, cid = dataset[0]

    print(img.shape)
    print(stroke)
    print(cid)



if __name__ == "__main__":
    main()
