PAD=0

def sequence_accuracy(logits, target, pad_idx=PAD):
    pred = logits.argmax(dim=-1)
    mask = target != pad_idx
    matches = ((pred == target) | ~mask)
    seq_correct = matches.all(dim=1)
    return seq_correct.float().mean()

def exact_match(pred_seq, target_seq):
    return int(pred_seq == target_seq)

def edit_distance(seq1, seq2):
    m, n = len(seq1), len(seq2)

    dp = [[0]*(n+1) for _ in range(m+1)]

    for i in range(m+1):
        dp[i][0] = i
    for j in range(n+1):
        dp[0][j] = j

    for i in range(1, m+1):
        for j in range(1, n+1):

            if seq1[i-1] == seq2[j-1]:
                cost = 0
            else:
                cost = 1

            dp[i][j] = min(
                dp[i-1][j] + 1,      # delete
                dp[i][j-1] + 1,      # insert
                dp[i-1][j-1] + cost  # replace
            )

    return dp[m][n]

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

        total_edits += edit_distance(p, t)
        total_tokens += len(t)

    return total_edits, total_tokens