from rapidfuzz.distance import Levenshtein

from utils.constants import PAD

def sequence_accuracy(logits, target, pad_idx=PAD):
    pred = logits.argmax(dim=-1)
    mask = target != pad_idx
    matches = ((pred == target) | ~mask)
    seq_correct = matches.all(dim=1)
    return seq_correct.float().mean()

def exact_match(pred_seq, target_seq):
    return int(pred_seq == target_seq)

def batch_cer(logits, target, pad_idx=PAD):
    pred = logits.argmax(dim=-1)

    total_edits = 0
    total_tokens = 0

    for p, t in zip(pred, target):

        p = p.tolist()
        t = t.tolist()

        # remove PAD
        p = [x for x, y in zip(p, t) if y != pad_idx]
        t = [x for x in t if x != pad_idx]

        total_edits += Levenshtein.distance(p, t)
        total_tokens += len(t)

    return total_edits, total_tokens