import torch
from torch.utils.data import DataLoader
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
from utils.split import load_split
from utils.collate import collate_fn

PAD = 0
EOS = 6
SOS = 7
VOCAB_SIZE = 8

def load_model(device, checkpoint_path="stroke_model.pt"):

    encoder = Image2FeatureEncoder().to(device)
    decoder = FeatureToStrokeDecoder(
        vocab_size=VOCAB_SIZE
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)

    encoder.load_state_dict(checkpoint["encoder"])
    decoder.load_state_dict(checkpoint["decoder"])

    encoder.eval()
    decoder.eval()

    return encoder, decoder


def generate_sequence_batch(encoder, decoder, images, device, max_len=30):

    B = images.size(0)

    features = encoder(images)
    memory = feature2sequence(features)

    # inizializza tutte le sequenze con SOS
    generated = torch.full((B, 1), SOS, dtype=torch.long, device=device)

    finished = torch.zeros(B, dtype=torch.bool, device=device)

    for _ in range(max_len):

        logits = decoder(generated, memory)
        
        next_token = logits[:, -1, :].argmax(dim=-1)  # (B,)
        next_token[finished] = EOS
        next_token = next_token.unsqueeze(1)

        generated = torch.cat([generated, next_token], dim=1)

        finished |= (next_token.squeeze(1) == EOS)

        if finished.all():
            break

    # post-process batch
    sequences = []

    for seq in generated:

        seq = seq.tolist()

        # rimuovi SOS
        if seq[0] == SOS:
            seq = seq[1:]

        # tronca a EOS
        if EOS in seq:
            seq = seq[:seq.index(EOS)]

        sequences.append(seq)

    return sequences

def main():

    cfg_data = load_config("configs/data.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples = load_samples()

    char2stroke = build_char2stroke(samples)
    char2id, id2char = build_char_id_mapping(char2stroke)
    samples = filter_valid_samples(samples, char2stroke)

    _, test_classes = load_split(cfg_data.split.split_path)

    test_samples = [
        s for s in samples
        if s["tag_code"] in test_classes
    ]

    transform = ResizeWithPadding.get_transform()

    test_dataset = StrokeDataset(
        test_samples,
        char2id,
        char2stroke,
        transform
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        collate_fn=collate_fn
    )

    encoder, decoder = load_model(device)

    with torch.no_grad():
        for images, strokes, labels in tqdm(test_loader):
            images = images.to(device)

            pred_sequences = generate_sequence_batch(
                encoder,
                decoder,
                images,
                device
            )

            for i in range(len(pred_sequences)):
                true = strokes[i].tolist()
                true = [t for t in true if t != PAD and t != EOS]

                print("Predicted:", pred_sequences[i])
                print("True     :", true)
                print("---")

if __name__ == "__main__":
    main()