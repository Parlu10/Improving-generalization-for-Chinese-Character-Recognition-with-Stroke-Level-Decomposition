import torch
from torch.nn.utils.rnn import pad_sequence

def collate_baseline(batch):
    images, strokes, char_ids = zip(*batch)

    images = torch.stack(images)

    #strokes = [torch.tensor(s) for s in strokes]
    padded = pad_sequence(strokes, batch_first=True, padding_value=0)

    mask = (padded != 0).bool()

    char_ids = torch.tensor(char_ids)

    return images, padded, mask, char_ids

def collate_fn(batch):

    images = []
    strokes = []
    labels = []

    PAD = 0
    EOS = 6

    for img, stroke_seq, label in batch:
        images.append(img)
        labels.append(label)

        seq = torch.cat([
            stroke_seq.long(),
            torch.tensor([EOS], dtype=torch.long)
        ])

        strokes.append(seq)
        
    images = torch.stack(images)

    max_len = max(s.size(0) for s in strokes)

    padded = []

    for s in strokes:
        pad = max_len - len(s)

        padded.append(torch.cat([s, torch.full((pad,), PAD, dtype=torch.long)]))

    strokes = torch.stack(padded)
    labels = torch.tensor(labels)
    return images, strokes, labels
