'''
This file imports the pickle file and does the split
between train and test set
'''

import os
import random
import torch

#experiments split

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

#paper splits

def order_chars_gb2312(chars):
    """
    Sort characters by their GB2312 code.
    For the 3,755 level-1 characters this is the standard HWDB class order,
    so "the first m classes" is well defined and deterministic.
    """
    return sorted(chars, key=lambda c: c.encode("gb2312"))

def split_by_class_paper(samples, m, test_size=1000, val_ratio=0.1, seed=42):
    """
    Paper protocol:
    - test  = the last `test_size` classes in GB2312 order
    - train = the first `m` classes
    - val   = a random fraction of the first `m` classes, removed from train.
              The paper has no validation set; it is needed here for
              model selection, and it stays zero-shot w.r.t. the final train set.
              Use val_ratio=0 to keep exactly m training classes.
    """
    all_chars = order_chars_gb2312({sample["tag_code"] for sample in samples})
    print("Numero totale classi:", len(all_chars))

    if len(all_chars) < m + test_size:
        raise ValueError(
            f"Not enough classes: {len(all_chars)} available, "
            f"need m + test_size = {m + test_size}"
        )

    # The test classes do not depend on m: every experiment is evaluated
    # on the same unseen characters, so results are comparable across m.
    test_chars = set(all_chars[-test_size:])
    train_pool = all_chars[:m]

    # Sanity check: no overlap between the training pool and the test classes
    assert test_chars.isdisjoint(train_pool), "Leakage between train and test"

    if val_ratio > 0:
        rng = random.Random(seed)  # local RNG, does not touch the global state
        shuffled = train_pool[:]
        rng.shuffle(shuffled)

        n_val = max(1, int(len(shuffled) * val_ratio))
        val_chars = set(shuffled[:n_val])
        train_chars = set(shuffled[n_val:])
    else:
        val_chars = set()
        train_chars = set(train_pool)

    print(f"Paper split (m={m})")
    print("Classi training:", len(train_chars))
    print("Classi validation:", len(val_chars))
    print("Classi test:", len(test_chars))

    return train_chars, val_chars, test_chars

def get_split_path(cfg_data):
    """
    Single source of truth for the split file location.
    In paper mode there is one file per m, so experiments never
    overwrite each other's split.
    """
    if cfg_data.split.mode == "paper":
        return os.path.join(
            os.path.dirname(cfg_data.split.split_path) or ".",
            f"paper_m{cfg_data.split.paper.m}.pt"
        )
    return cfg_data.split.split_path

def load_or_create_split(samples, split_path, train_ratio=0.7, val_ratio=0.15,
                         seed=42, mode="random", m=None, test_size=1000):

    if os.path.exists(split_path):
        split = torch.load(split_path, weights_only=True)

        # Protect against a stale file created with a different m
        if mode == "paper" and split.get("m") != m:
            raise ValueError(
                f"Split file {split_path} was created with m={split.get('m')}, "
                f"but m={m} was requested"
            )

        train_chars = set(split["train_chars"])
        val_chars = set(split["val_chars"])
        test_chars = set(split["test_chars"])

    else:
        if mode == "paper":
            if m is None:
                raise ValueError("mode='paper' requires m")

            train_chars, val_chars, test_chars = split_by_class_paper(
                samples,
                m=m,
                test_size=test_size,
                val_ratio=val_ratio,
                seed=seed
            )
        else:
            _, _, _, train_chars, val_chars, test_chars = split_by_class(
                samples,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                seed=seed
            )

        # Sorted lists: the saved file is deterministic across runs.
        # The "m" key is ignored by load_split, so the format stays compatible.
        torch.save({
            "train_chars": sorted(train_chars),
            "val_chars": sorted(val_chars),
            "test_chars": sorted(test_chars),
            "m": m if mode == "paper" else None,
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


    
