import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from models.zero_shot_baseline import ZeroShotBaseline
from utils.split import load_or_create_split, split_by_class
from datasets.stroke_dataset import (
    StrokeDataset,
    build_char2stroke,
    build_char_id_mapping,
    filter_valid_samples
)
from utils.collate import collate_baseline
from datasets.transforms import ResizeWithPadding
from datasets.pickle_utils import load_samples
from utils.load_config import load_config

def main():

    cfg = load_config("configs/baseline.yaml")
    cfg_data = load_config("configs/data.yaml")

    img_size = cfg_data.data.img_size

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"L'addestramento avverrà su: {device}")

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

    my_transform = ResizeWithPadding.get_transform(img_size=img_size)

    dataset = StrokeDataset(train_samples, char2id, char2stroke, my_transform)

    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        collate_fn=collate_baseline
    )

    model = ZeroShotBaseline(d=cfg.embedding_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.train.lr)
    criterion = nn.CrossEntropyLoss()
    t = cfg.train.temperature

    for epoch in range(cfg.train.num_epochs):
        model.train()
        total_loss = 0.0

        for images, strokes, mask, _ in tqdm(dataloader):

            images = images.to(device)
            strokes = strokes.to(device)
            mask = mask.to(device)

            v_img, v_stroke = model(images, strokes, mask)

            logits = torch.matmul(v_img, v_stroke.T) / t

            labels = torch.arange(logits.size(0), device=device)

            loss_i = criterion(logits, labels)
            loss_s = criterion(logits.T, labels)
            loss = (loss_i + loss_s)

            total_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        print(f"Epoch {epoch+1}, Loss: {total_loss/len(dataloader):.10f}")

    torch.save(model.state_dict(), cfg.saved_model)
    print(f"Modello salvato in {cfg.saved_model}")

if __name__ == '__main__':
    main()