"""
P-K batch sampler per il training con SupCon.

Ogni batch contiene P caratteri distinti, con K campioni ciascuno
(batch_size = P*K). Una frazione dei P caratteri per batch viene scelta
deliberatamente da coppie confondibili di training (vedi
utils/confusable_pairs.py), cosi' gli hard negatives sono garantiti
presenti nel batch invece di sperare che capitino per caso; il resto e'
campionato casualmente per non restringere l'apprendimento ai soli casi
gia' noti.
"""

import random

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
        samples: lista di sample del training set (stessa struttura usata
                 da StrokeDataset), ognuno con "tag_code" -> carattere.
        char2id: dict char -> id (serve solo per coerenza, non usato
                 direttamente nel sampling qui).
        confusable_pairs: dict char -> lista di caratteri confondibili,
                 prodotto da build_train_confusable_pairs (solo caratteri
                 di training).
        P: numero di caratteri distinti per batch.
        K: numero di campioni per carattere in ogni batch.
        hard_negative_fraction: frazione (0-1) dei P caratteri per batch
                 scelta deliberatamente in modo da includere coppie
                 confondibili, invece che a caso.
        """
        self.P = P
        self.K = K
        self.batch_size = P * K
        self.hard_negative_fraction = hard_negative_fraction
        self.rng = random.Random(seed)

        # char -> lista di indici (nel dataset) dei suoi campioni
        self.char_to_indices = {}
        for idx, s in enumerate(samples):
            char = s["tag_code"]
            self.char_to_indices.setdefault(char, []).append(idx)

        # teniamo solo i caratteri con almeno min_samples_per_char campioni
        # disponibili. Usare 1 permetterebbe positivi duplicati (K copie
        # della stessa identica immagine, se il transform non e' stocastico);
        # usare K pieno escluderebbe del tutto i caratteri piu' rari dal
        # training (dato che con SupCon attivo il train_loader usa SOLO
        # questo sampler). Il valore 2 e' un compromesso: garantisce almeno
        # due immagini realmente distinte come positivi, senza escludere i
        # caratteri con poche decine di campioni.
        min_samples_per_char = min(2, self.K)
        self.available_chars = [
            c for c, idxs in self.char_to_indices.items() if len(idxs) >= min_samples_per_char
        ]

        # caratteri che hanno almeno un confondibile anch'esso presente
        # nel training set (con almeno 1 campione)
        self.chars_with_confusable = [
            c for c in self.available_chars
            if any(other in self.char_to_indices for other in confusable_pairs.get(c, []))
        ]
        self.confusable_pairs = confusable_pairs

        if len(self.chars_with_confusable) == 0:
            print(
                "ATTENZIONE: nessuna coppia confondibile disponibile nel training set "
                "con la soglia scelta. Il sampler campionera' solo in modo casuale, "
                "ricadendo di fatto su un P-K sampler standard senza hard negatives "
                "espliciti."
            )

        # numero di batch per epoca: stessa quantita' di campioni totali
        # vista in un'epoca standard, arrotondata al multiplo di batch_size
        self.n_samples = len(samples)
        self.n_batches = self.n_samples // self.batch_size

    def _sample_indices_for_char(self, char, k):
        idxs = self.char_to_indices[char]
        if len(idxs) >= k:
            return self.rng.sample(idxs, k)
        # meno di k campioni disponibili per questo carattere: campiona
        # con ripetizione per completare comunque K
        return [self.rng.choice(idxs) for _ in range(k)]

    def _build_one_batch(self):
        chosen_chars = set()
        batch_indices = []

        n_hard = int(round(self.P * self.hard_negative_fraction))
        n_hard = min(n_hard, len(self.chars_with_confusable))

        # --- parte "hard": scegli coppie confondibili ---
        # Le coppie vengono aggiunte in modo ATOMICO: o entrano entrambi i
        # caratteri della coppia, o non entra nessuno dei due. Un anchor
        # aggiunto senza il suo confondibile vanificherebbe lo scopo (nel
        # batch ci sarebbe un carattere "difficile" ma non il suo hard
        # negative specifico).
        attempts = 0
        max_attempts = n_hard * 20
        while len(chosen_chars) < n_hard and attempts < max_attempts:
            attempts += 1

            if len(chosen_chars) + 2 > self.P:
                break  # non c'e' piu' spazio per un'altra coppia completa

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

        # --- parte casuale: riempi il resto dei P slot ---
        remaining_pool = [c for c in self.available_chars if c not in chosen_chars]
        self.rng.shuffle(remaining_pool)

        while len(chosen_chars) < self.P and remaining_pool:
            chosen_chars.add(remaining_pool.pop())

        # --- costruisci il batch: K campioni per ogni carattere scelto ---
        for char in chosen_chars:
            batch_indices.extend(self._sample_indices_for_char(char, self.K))

        self.rng.shuffle(batch_indices)
        return batch_indices

    def __iter__(self):
        for _ in range(self.n_batches):
            yield self._build_one_batch()

    def __len__(self):
        return self.n_batches
