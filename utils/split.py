'''
This file imports the pickle file and does the split
between train and test set
'''

import os
import random
import torch

from datasets.stroke_dataset import load_stroke_file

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

def split_full(samples):
    """
    Training on every class present in the samples: no validation and no
    test split. Used for the seen-character setting, where the evaluation
    is done on an external dataset (ICDAR2013) with its own split file.
    """
    train_chars = {sample["tag_code"] for sample in samples}

    print("Full split (training on all classes)")
    print("Classi training:", len(train_chars))

    return train_chars, set(), set()

#paper splits

def order_chars_gb2312(chars):
    """
    Sort characters by their GB2312 code.
    For the 3,755 level-1 characters this is the standard HWDB class order,
    so "the first m classes" is well defined and deterministic.
    """
    return sorted(chars, key=lambda c: c.encode("gb2312"))

def load_canonical_charset(stroke_filename="decompose-stroke-3755.txt"):
    """
    The canonical list of the 3,755 level-1 characters, in GB2312 order.

    The paper's "first m classes" and "last 1000 classes" are defined on this
    canonical charset, not on the classes that happen to be present in the
    samples: HWDB is missing 15 of the 3,755 characters, so deriving the
    zones from the samples would shift the class boundaries.
    """
    base_path = os.path.dirname(os.path.abspath(__file__))
    stroke_path = os.path.join(base_path, '..', 'data', stroke_filename)

    char2stroke = load_stroke_file(stroke_path)

    return order_chars_gb2312(char2stroke.keys())

def split_by_class_paper(samples=None, m=1000, test_size=1000, val_ratio=0.1, seed=42):
    """
    Paper protocol, with zones defined on the canonical 3,755-character
    charset (GB2312 order), not on the classes present in the samples:
    - test  = the last `test_size` classes of the canonical charset
    - train = the first `m` classes of the canonical charset
    - val   = a random fraction of the first `m` classes, removed from train.
              The paper has no validation set; it is needed here for
              model selection, and it stays zero-shot w.r.t. the final train set.
              Use val_ratio=0 to keep exactly m training classes.

    `samples` (optional) is used only for diagnostics: HWDB is missing some
    canonical characters, so a few of the first m classes may end up with
    no training samples (a data-availability fact, not a split bug).
    """
    canonical = load_canonical_charset()
    print("Numero classi canoniche (file decompose):", len(canonical))

    if len(canonical) < m + test_size:
        raise ValueError(
            f"Not enough classes: {len(canonical)} available, "
            f"need m + test_size = {m + test_size}"
        )

    # The test classes do not depend on m: every experiment is evaluated
    # on the same unseen characters, so results are comparable across m.
    test_chars = set(canonical[-test_size:])
    train_pool = canonical[:m]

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

    if samples is not None:
        sample_chars = {s["tag_code"] for s in samples}
        missing = [c for c in train_pool if c not in sample_chars]
        if missing:
            print(f"ATTENZIONE: {len(missing)} delle prime {m} classi non hanno "
                  f"campioni HWDB (nessun sample di training per quelle classi): "
                  f"{missing}")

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
    if cfg_data.split.mode == "full":
        return os.path.join(
            os.path.dirname(cfg_data.split.split_path) or ".",
            "full_split.pt"
        )
    return cfg_data.split.split_path

def create_split(samples, split_path, train_ratio=0.7, val_ratio=0.15,
                 seed=42, mode="random", m=None, test_size=1000):
    """
    Always recomputes the split from scratch and saves it to split_path
    (a fixed seed makes the result deterministic, so recomputing is safe
    and a stale file created with different settings is never reused).
    The saved file is read back by inference.py and the baselines.
    """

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
    elif mode == "full":
        train_chars, val_chars, test_chars = split_full(samples)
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


    
