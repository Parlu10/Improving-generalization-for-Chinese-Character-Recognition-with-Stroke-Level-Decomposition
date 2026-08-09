"""
P-K batch sampler for training with SupCon.

Each batch contains P distinct characters, with K samples each
(batch_size = P*K). A fraction of the P characters per batch is deliberately
chosen from confusable training pairs (see
utils/confusable_pairs.py), so hard negatives are guaranteed to be present
in the batch instead of hoping they occur by chance; the rest is
sampled randomly to avoid restricting learning to known cases only.
"""

import random

import torch
from torch.utils.data import Sampler


class PKBatchSampler(Sampler):
    def __init__(
        self,
        samples,
        char2id,
        confusable_pairs,
        P=16,
        K=4,
        hard_negative_fraction=0.5,
        seed=42,
    ):
        """
        samples: list of training set samples (same structure used by
                 StrokeDataset), each with "tag_code" -> character.
        char2id: dict char -> id (kept only for consistency, not used
                 directly in sampling here).
        confusable_pairs: dict char -> list of confusable characters,
                 produced by build_train_confusable_pairs (only training
                 characters).
        P: number of distinct characters per batch.
        K: number of samples per character in each batch.
        hard_negative_fraction: fraction (0-1) of the P characters per batch
                 deliberately chosen to include confusable pairs,
                 instead of at random.
        """
        self.P = P
        self.K = K
        self.batch_size = P * K
        self.hard_negative_fraction = hard_negative_fraction
        self.rng = random.Random(seed)

        # char -> list of indices (in the dataset) of its samples
        self.char_to_indices = {}
        for idx, s in enumerate(samples):
            char = s["tag_code"]
            self.char_to_indices.setdefault(char, []).append(idx)

        # keep only characters with at least min_samples_per_char samples
        # available. Using 1 would allow duplicated positives (K copies
        # of the exact same image, if the transform is not stochastic);
        # using the full K would exclude the rarest characters entirely from
        # training (since with SupCon active the train_loader uses ONLY
        # this sampler). The value 2 is a compromise: it guarantees at least
        # two truly distinct images as positives, without excluding
        # characters with a few dozen samples.
        min_samples_per_char = min(2, self.K)
        self.available_chars = [
            c for c, idxs in self.char_to_indices.items() if len(idxs) >= min_samples_per_char
        ]

        # characters that have at least one confusable also present
        # in the training set (with at least 1 sample)
        self.chars_with_confusable = [
            c for c in self.available_chars
            if any(other in self.char_to_indices for other in confusable_pairs.get(c, []))
        ]
        self.confusable_pairs = confusable_pairs

        if len(self.chars_with_confusable) == 0:
            print(
                "WARNING: no confusable pairs available in the training set "
                "with the chosen threshold. The sampler will only sample randomly, "
                "effectively falling back to a standard P-K sampler without explicit "
                "hard negatives."
            )

        # number of batches per epoch: same total number of samples
        # seen in a standard epoch, rounded to a multiple of batch_size
        self.n_samples = len(samples)
        self.n_batches = self.n_samples // self.batch_size

    def _sample_indices_for_char(self, char, k):
        idxs = self.char_to_indices[char]
        if len(idxs) >= k:
            return self.rng.sample(idxs, k)
        # fewer than k samples available for this character: sample
        # with replacement to still complete K
        return [self.rng.choice(idxs) for _ in range(k)]

    def _build_one_batch(self):
        chosen_chars = set()
        batch_indices = []

        n_hard = int(round(self.P * self.hard_negative_fraction))
        n_hard = min(n_hard, len(self.chars_with_confusable))

        # --- "hard" part: choose confusable pairs ---
        # Pairs are added ATOMICALLY: either both characters of the pair
        # enter, or neither does. An anchor added without its confusable
        # would defeat the purpose (the batch would contain a "difficult"
        # character but not its specific hard negative).
        attempts = 0
        max_attempts = n_hard * 20
        while len(chosen_chars) < n_hard and attempts < max_attempts:
            attempts += 1

            if len(chosen_chars) + 2 > self.P:
                break  # no more room for another complete pair

            anchor_char = self.rng.choice(self.chars_with_confusable)
            if anchor_char in chosen_chars:
                continue

            candidates = [
                c for c in self.confusable_pairs.get(anchor_char, [])
                if c in self.char_to_indices and c not in chosen_chars
            ]
            if not candidates:
                continue

            confusable_char = self.rng.choice(candidates)

            chosen_chars.add(anchor_char)
            chosen_chars.add(confusable_char)

        # --- random part: fill the remaining P slots ---
        remaining_pool = [c for c in self.available_chars if c not in chosen_chars]
        self.rng.shuffle(remaining_pool)

        while len(chosen_chars) < self.P and remaining_pool:
            chosen_chars.add(remaining_pool.pop())

        # --- build the batch: K samples for each chosen character ---
        for char in chosen_chars:
            batch_indices.extend(self._sample_indices_for_char(char, self.K))

        self.rng.shuffle(batch_indices)
        return batch_indices

    def __iter__(self):
        for _ in range(self.n_batches):
            yield self._build_one_batch()

    def __len__(self):
        return self.n_batches


class MixedBatchSampler(Sampler):
    def __init__(self, real_len, synthetic_len, batch_size, synthetic_ratio, seed=0):
        self.real_len = real_len
        self.synthetic_offset = real_len  # synthetic indices start after the real ones in the ConcatDataset
        self.synthetic_len = synthetic_len
        self.batch_size = batch_size
        self.k_syn = round(batch_size * synthetic_ratio)
        self.k_syn = min(self.k_syn, batch_size - 1)
        self.k_real = batch_size - self.k_syn
        # number of batches per epoch anchored to the REAL dataset, not the total:
        # so exposure to real data stays constant as the ratio changes
        self.num_batches = real_len // self.k_real
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        real_perm = torch.randperm(self.real_len, generator=g).tolist()

        for b in range(self.num_batches):
            real_idx = real_perm[b*self.k_real : (b+1)*self.k_real]
            # sampling WITH replacement from the synthetic pool: the pool is small
            # (n_chars * n_font), but the heavy augmentation guarantees diversity on every draw
            syn_idx = torch.randint(
                0, self.synthetic_len, (self.k_syn,), generator=g
            ).tolist()
            syn_idx = [i + self.synthetic_offset for i in syn_idx]
            yield real_idx + syn_idx

    def __len__(self):
        return self.num_batches

class OversampledRandomSampler(torch.utils.data.Sampler):
    """Campiona con reinserimento un numero di indici arbitrario,
    cosicche' un'epoca sintetica possa avere lo stesso peso (in batch)
    di un'epoca reale, nonostante il pool base sia molto piu' piccolo."""
    def __init__(self, dataset_len, samples_per_epoch, seed=0):
        self.dataset_len = dataset_len
        self.samples_per_epoch = samples_per_epoch
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.randint(
            0, self.dataset_len, (self.samples_per_epoch,), generator=g
        ).tolist()
        return iter(indices)

    def __len__(self):
        return self.samples_per_epoch
