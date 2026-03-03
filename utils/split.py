'''
This file imports the pickle file and does the split
between train and test set
'''

import os
import pickle
import bz2
import random
from tqdm import tqdm

class TqdmWrapper:
    def __init__(self, wrapped, pbar):
        self.wrapped = wrapped
        self.pbar = pbar

    def read(self, size):
        res = self.wrapped.read(size)
        self.pbar.update(len(res))
        return res

    def readline(self):
        res = self.wrapped.readline()
        self.pbar.update(len(res))
        return res

def load_samples(filename="samples_data.pkl.bz2", debug=False, debug_samples=1000, seed=42):
    base_path = os.path.dirname(os.path.abspath(__file__))
    # Assicurati che il percorso sia corretto rispetto a dove si trova split.py
    export_path = os.path.join(base_path, '..', 'data', filename)
    
    file_size = os.path.getsize(export_path)
    print(f"Caricamento di {filename} ({file_size / (1024**2):.2f} MB)...")
    
    with bz2.open(export_path, 'rb') as f:
        with tqdm(total=file_size, unit='B', unit_scale=True, desc="Decompressione") as pbar:
            # Passiamo sia il file che la barra alla classe wrapper
            samples = pickle.load(TqdmWrapper(f, pbar))
    
    if debug:
        print("\n[DEBUG MODE ATTIVO]")
        random.seed(seed)
        random.shuffle(samples)
        samples = samples[:debug_samples]
        print(f"Sample ridotti a: {len(samples)}")

    return samples
        
def split_by_class(samples, train_ratio=0.8, seed=42):

    random.seed(seed)

    all_chars = sorted({sample["tag_code"] for sample in samples})
    print("Numero totale classi:", len(all_chars))

    random.shuffle(all_chars)

    split_index = int(train_ratio * len(all_chars))
    train_chars = set(all_chars[:split_index])
    test_chars  = set(all_chars[split_index:])

    print("Classi training:", len(train_chars))
    print("Classi test:", len(test_chars))

    train_samples = [
        sample for sample in samples
        if sample["tag_code"] in train_chars
    ]

    test_samples = [
        sample for sample in samples
        if sample["tag_code"] in test_chars
    ]

    print("Sample training:", len(train_samples))
    print("Sample test:", len(test_samples))

    return train_samples, test_samples, train_chars, test_chars
    
if __name__=="__main__":
    samples = load_samples()

    train_samples, test_samples, train_chars, test_chars = split_by_class(
        samples,
        train_ratio=0.8,
        seed=42
    )

    print("\nPrime 10 classi training:")
    for c in list(train_chars)[:10]:
        print(c)

    print("\nPrime 10 classi test:")
    for c in list(test_chars)[:10]:
        print(c)


    
