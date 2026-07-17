"""
Costruisce le coppie di caratteri "confondibili" (stessa sequenza di stroke,
o sequenza molto vicina) ristrette al training set.

Fondamentale: NON usiamo il file di confusione prodotto da inference.py,
perche' quello contiene coppie osservate sul test set -- e per definizione
del tuo split a livello di carattere, i caratteri di test non compaiono mai
in training. Usare quelle coppie come hard negatives nei batch di training
sarebbe semplicemente impossibile (le immagini di quei caratteri non
esistono nel training set).

Qui costruiamo invece la struttura di confondibilita' interna al training
set: coppie di caratteri di training che condividono la stessa sequenza di
stroke esatta (edit_distance=0, i casi gia' identificati da
build_confusable_set) oppure una sequenza molto vicina (edit_distance<=1),
utile per avere un pool di hard negatives piu' ampio.
"""

from rapidfuzz.distance import Levenshtein


def build_train_confusable_pairs(char2stroke, train_chars, max_edit_distance=1):
    """
    char2stroke: dict completo char -> lista di stroke (come costruito da
                 build_char2stroke).
    train_chars: set/list dei caratteri appartenenti al training set.
    max_edit_distance: soglia di edit distance tra sequenze di stroke per
                 considerare due caratteri "confondibili". 0 = solo sequenze
                 identiche (equivalente a build_confusable_set). 1 = anche
                 sequenze che differiscono per un solo stroke (piu' pool di
                 hard negatives, utile se il pool con edit_distance=0 e'
                 troppo piccolo).

    returns: dict char -> list di caratteri confondibili (solo tra
             caratteri di training).
    """
    train_chars = set(train_chars) & set(char2stroke.keys())
    train_list = sorted(train_chars)

    confusable = {c: [] for c in train_list}

    if max_edit_distance == 0:
        # scorciatoia efficiente: raggruppa per sequenza esatta (stesso
        # criterio di build_lexicon/build_confusable_set, ma ristretto al
        # training set)
        lexicon = {}
        for c in train_list:
            key = tuple(char2stroke[c])
            lexicon.setdefault(key, []).append(c)

        for chars_in_group in lexicon.values():
            if len(chars_in_group) < 2:
                continue
            for c in chars_in_group:
                confusable[c] = [other for other in chars_in_group if other != c]

        return confusable

    # caso generale (max_edit_distance >= 1): confronto a coppie.
    # Con ~3700 caratteri di training questo e' O(n^2) confronti di
    # sequenze corte (max ~24 token): dell'ordine di qualche milione di
    # operazioni, accettabile come pre-processing one-off prima del
    # training (va fatto una volta sola, non ad ogni epoca).
    for i, c1 in enumerate(train_list):
        seq1 = char2stroke[c1]
        for c2 in train_list[i + 1:]:
            seq2 = char2stroke[c2]

            # scarto rapido: se le lunghezze differiscono di piu' della
            # soglia, l'edit distance non puo' essere <= max_edit_distance
            if abs(len(seq1) - len(seq2)) > max_edit_distance:
                continue

            dist = Levenshtein.distance(seq1, seq2)
            if dist <= max_edit_distance:
                confusable[c1].append(c2)
                confusable[c2].append(c1)

    return confusable


def summarize_confusable_pairs(confusable):
    """Statistiche rapide, utili per decidere max_edit_distance."""
    n_with_confusions = sum(1 for v in confusable.values() if len(v) > 0)
    total_chars = len(confusable)
    avg_confusions = (
        sum(len(v) for v in confusable.values()) / n_with_confusions
        if n_with_confusions > 0 else 0
    )

    print(f"Caratteri di training con almeno un confondibile: {n_with_confusions}/{total_chars}")
    print(f"Media di confondibili per carattere (tra quelli che ne hanno): {avg_confusions:.1f}")
