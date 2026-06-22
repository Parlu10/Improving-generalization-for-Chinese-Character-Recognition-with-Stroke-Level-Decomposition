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
    feature2sequence,
    generate_square_subsequent_mask
)
from utils.load_config import load_config
from utils.metrics import batch_cer, sequence_accuracy
from utils.split import load_or_create_split
from torch.utils.tensorboard import SummaryWriter
from utils.collate import collate_fn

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

def train():
    cfg_data = load_config("configs/data.yaml")

    seed = cfg_data.split.seed

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    samples = load_samples()

    char2stroke = build_char2stroke(samples)
    char2id, _ = build_char_id_mapping(char2stroke)
    valid_samples = filter_valid_samples(samples, char2stroke)

    split_path = cfg_data.split.split_path

    train_chars, val_chars, _ = load_or_create_split(
        valid_samples,
        split_path,
        train_ratio=cfg_data.split.train_ratio,
        val_ratio=cfg_data.split.val_ratio,
        seed=seed
    )
    
    train_samples = [
        s for s in valid_samples
        if s["tag_code"] in train_chars
    ]

    val_samples = [
        s for s in valid_samples
        if s["tag_code"] in val_chars
    ]

    my_transform = ResizeWithPadding.get_transform()

    train_dataset = StrokeDataset(train_samples, char2id, char2stroke, my_transform)

    val_dataset = StrokeDataset(val_samples, char2id, char2stroke, my_transform)

    cuda_kwargs = {'pin_memory': True} if device.type == 'cuda' else {}

    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        collate_fn=collate_fn,
        **cuda_kwargs
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=64,
        shuffle=False,
        collate_fn=collate_fn,
        **cuda_kwargs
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

    writer = SummaryWriter(log_dir="runs/experiment1")

    num_epochs = 20
    best_val = float("inf")

    for epoch in range(num_epochs):

        encoder.train()
        decoder.train()

        total_loss = 0
        for images, strokes, _ in tqdm(train_loader, desc=f"Train {epoch+1}/{num_epochs}"):
            images = images.to(device)
            strokes = strokes.to(device)

            decoder_input, target = build_decoder_sequences(strokes)
            optimizer.zero_grad()
            features = encoder(images)
            seq = feature2sequence(features)
            #generating mask
            T = decoder_input.size(1)
            tgt_mask = generate_square_subsequent_mask(T)
            #
            logits = decoder(
                decoder_input,
                seq,
                tgt_mask=tgt_mask
            )
            loss = criterion(
                logits.reshape(-1, VOCAB_SIZE),
                target.reshape(-1)
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        writer.add_scalar("Loss/Train", avg_loss, epoch)

        #Validation Set

        encoder.eval()
        decoder.eval()

        val_loss = 0
        val_seq_acc = 0
        val_edits = 0
        val_tokens = 0
        val_cer = 0

        with torch.no_grad():
        
            for images, strokes, _ in tqdm(val_loader, desc=f"Val {epoch+1}/{num_epochs}", leave=False):
            
                images = images.to(device)
                strokes = strokes.to(device)

                decoder_input, target = build_decoder_sequences(strokes)

                features = encoder(images)
                seq = feature2sequence(features)

                T = decoder_input.size(1)
                tgt_mask = generate_square_subsequent_mask(T)

                logits = decoder(
                    decoder_input,
                    seq,
                    tgt_mask
                )

                edits, tokens = batch_cer(logits, target)
                val_edits += edits
                val_tokens += tokens
                val_cer += val_edits / val_tokens


                loss = criterion(
                    logits.reshape(-1, VOCAB_SIZE),
                    target.reshape(-1)
                )

                val_loss += loss.item()

                seq_acc = sequence_accuracy(
                    logits,
                    target,
                    PAD
                )

                val_seq_acc += seq_acc.item()

        avg_val_loss = val_loss / len(val_loader)
        avg_val_seq_acc = val_seq_acc / len(val_loader)
        avg_val_cer = val_cer / len(val_loader)

        print(f"Epoch {epoch+1} | Train {avg_loss:.4f} | Val {avg_val_loss:.4f} | SeqAcc {avg_val_seq_acc:.4f} | ValCER {avg_val_cer:.4f}")

        writer.add_scalar("Loss/Validation", avg_val_loss, epoch)
        writer.add_scalar("Accuracy/Sequence",avg_val_seq_acc,epoch)
        writer.add_scalar("CER",avg_val_cer,epoch)

        if avg_val_loss < best_val:
            best_val = avg_val_loss

            torch.save({
                "encoder": encoder.state_dict(),
                "decoder": decoder.state_dict(),
                "optimizer": optimizer.state_dict(),
                "char2id": char2id,
                "epoch": epoch + 1,
                "best_val_loss": best_val
            }, "stroke_model.pt")

    writer.close()


if __name__ == "__main__":
    train()