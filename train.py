import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
from tqdm import tqdm
from datasets.pickle_utils import load_samples
from datasets.stroke_dataset import (
    StrokeDataset,
    build_char2stroke,
    build_char_id_mapping,
    filter_valid_samples
)
from datasets.transforms import ResizeWithPadding
from models.image_to_feature_encoder import Image2FeatureEncoder
from models.feature_to_stroke_decoder import (
    FeatureToStrokeDecoder,
    feature2sequence
)
from utils.load_config import load_config
from utils.split import load_or_create_split

PAD = 0
EOS = 6
SOS = 7
VOCAB_SIZE = 8

def build_decoder_sequences(strokes):

    B, T = strokes.shape

    sos = torch.full((B, 1), SOS, dtype=torch.long, device=strokes.device)
    eos = torch.full((B, 1), EOS, dtype=torch.long, device=strokes.device)

    decoder_input = torch.cat([sos, strokes], dim=1)
    target = torch.cat([strokes, eos], dim=1)

    return decoder_input, target


def collate_fn(batch):
    images = []
    strokes = []
    labels = []

    for img, stroke_seq, label in batch:
        images.append(img)
        strokes.append(stroke_seq.clone().detach().long())
        labels.append(label)

    images = torch.stack(images)
    max_len = max([s.size(0) for s in strokes])

    padded_strokes = []
    for s in strokes:

        pad_len = max_len - s.size(0)

        padded = torch.cat([
            s,
            torch.full((pad_len,), PAD, dtype=torch.long)
        ])

        padded_strokes.append(padded)

    strokes = torch.stack(padded_strokes)
    labels = torch.tensor(labels)
    return images, strokes, labels


def train():
    cfg_data = load_config("configs/data.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    samples = load_samples()

    char2stroke = build_char2stroke(samples)
    char2id, _ = build_char_id_mapping(char2stroke)
    valid_samples = filter_valid_samples(samples, char2stroke)

    split_path = cfg_data.split.split_path

    train_chars, _ = load_or_create_split(
        valid_samples,
        split_path,
        train_ratio=cfg_data.split.train_ratio,
        seed=cfg_data.split.seed
    )
    
    train_samples = [
        s for s in samples
        if s["tag_code"] in train_chars
    ]

    my_transform = ResizeWithPadding.get_transform()

    dataset = StrokeDataset(train_samples, char2id, char2stroke, my_transform)

    dataloader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True,
        collate_fn=collate_fn
    )

    encoder = Image2FeatureEncoder().to(device)

    decoder = FeatureToStrokeDecoder(
        vocab_size=VOCAB_SIZE
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD)
    optimizer = optim.Adadelta(
        list(encoder.parameters()) +
        list(decoder.parameters()),
        lr=1.0
    )

    num_epochs = 20
    for epoch in range(num_epochs):

        encoder.train()
        decoder.train()

        total_loss = 0
        for images, strokes, _ in tqdm(dataloader):
            images = images.to(device)
            strokes = strokes.to(device)

            decoder_input, target = build_decoder_sequences(strokes)
            optimizer.zero_grad()
            features = encoder(images)
            seq = feature2sequence(features)
            logits = decoder(
                decoder_input,
                seq
            )
            loss = criterion(
                logits.reshape(-1, VOCAB_SIZE),
                target.reshape(-1)
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)

        print(f"Epoch {epoch+1} | Loss {avg_loss:.4f}")

    torch.save({
        "encoder": encoder.state_dict(),
        "decoder": decoder.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch
    }, "stroke_model.pt")


if __name__ == "__main__":
    train()