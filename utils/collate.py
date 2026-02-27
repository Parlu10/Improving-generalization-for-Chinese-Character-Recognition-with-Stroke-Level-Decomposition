import torch
from torch.nn.utils.rnn import pad_sequence

def collate_fn(batch):
    images, strokes, char_ids = zip(*batch)

    images = torch.stack(images)

    #strokes = [torch.tensor(s) for s in strokes]
    padded = pad_sequence(strokes, batch_first=True, padding_value=0)

    mask = (padded != 0).bool()

    char_ids = torch.tensor(char_ids)

    return images, padded, mask, char_ids