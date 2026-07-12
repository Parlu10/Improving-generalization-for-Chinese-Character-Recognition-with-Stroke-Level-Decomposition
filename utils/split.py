'''
This file imports the pickle file and does the split
between train and test set
'''

import os
import random
import torch
        
def split_by_class(samples, train_ratio=0.7, val_ratio=0.15, seed=42):

    random.seed(seed)

    all_chars = sorted({sample["tag_code"] for sample in samples})
    print("Numero totale classi:", len(all_chars))

    random.shuffle(all_chars)

    n = len(all_chars)

    train_end = int(train_ratio * n)
    val_end = train_end + int(val_ratio * n)

    train_chars = set(all_chars[:train_end])
    val_chars = set(all_chars[train_end:val_end])
    test_chars = set(all_chars[val_end:])

    print("Classi training:", len(train_chars))
    print("Classi validation:", len(val_chars))
    print("Classi test:", len(test_chars))

    train_samples = [
        sample for sample in samples
        if sample["tag_code"] in train_chars
    ]

    val_samples = [
        s for s in samples
        if s["tag_code"] in val_chars
    ]

    test_samples = [
        sample for sample in samples
        if sample["tag_code"] in test_chars
    ]

    print("Sample training:", len(train_samples))
    print("Sample validation:", len(val_samples))
    print("Sample test:", len(test_samples))

    return (
        train_samples,
        val_samples,
        test_samples,
        train_chars,
        val_chars,
        test_chars
    )

def load_or_create_split(samples, split_path, train_ratio=0.7, val_ratio=0.15, seed=42):

    if os.path.exists(split_path):
        split = torch.load(split_path, weights_only=True)

        train_chars = set(split["train_chars"])
        val_chars = set(split["val_chars"])
        test_chars = set(split["test_chars"])

    else:

        _, _, _, train_chars, val_chars, test_chars = split_by_class(
            samples,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed
        )

        torch.save({
            "train_chars": list(train_chars),
            "val_chars": list(val_chars),
            "test_chars": list(test_chars)
        }, split_path)

        print(f"Split salvato in {split_path}")

    return train_chars, val_chars, test_chars

def load_split(split_path):

    if not os.path.exists(split_path):
        raise FileNotFoundError(
            f"Split file non trovato: {split_path}. "
            "Esegui prima il training per generarlo."
        )
    split = torch.load(split_path, weights_only=True)

    train_chars = set(split["train_chars"])
    val_chars = set(split["val_chars"])
    test_chars = set(split["test_chars"])

    return train_chars, val_chars, test_chars
    
#if __name__=="__main__":
#    samples = load_samples()
#
#    train_samples, test_samples, train_chars, test_chars = split_by_class(
#        samples,
#        train_ratio=0.8,
#        seed=42
#    )
#
#    print("\nPrime 10 classi training:")
#    for c in list(train_chars)[:10]:
#        print(c)
#
#    print("\nPrime 10 classi test:")
#    for c in list(test_chars)[:10]:
#        print(c)


    
