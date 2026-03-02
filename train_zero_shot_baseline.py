import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from models.zero_shot_baseline import ZeroShotBaseline
from utils.split import load_samples, split_by_class
from datasets.stroke_dataset import (
    StrokeDataset,
    build_char2stroke,
    build_char_id_mapping,
    filter_valid_samples
)
from utils.collate import collate_fn
from datasets.transforms import ResizeWithPadding

def main():

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"L'addestramento avverrà su: {device}")

    samples = load_samples()

    train_samples, test_samples, _, _ = split_by_class(samples)

    char2stroke = build_char2stroke(train_samples)
    char2id, id2char = build_char_id_mapping(char2stroke)
    valid_samples = filter_valid_samples(samples, char2stroke)

    my_transform = ResizeWithPadding.get_transform(img_size=32, num_channels=1)

    dataset = StrokeDataset(valid_samples, char2id, char2stroke, my_transform)

    dataloader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn
    )

    model = ZeroShotBaseline(d=256).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CosineEmbeddingLoss()

    num_epochs = 2

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0

        for images, strokes, mask, _ in tqdm(dataloader):

            images = images.to(device)
            strokes = strokes.to(device)
            mask = mask.to(device)

            v_img, v_stroke = model(images, strokes, mask)

            batch_size = v_img.size(0)
            target = torch.ones(batch_size, device=device)

            loss = criterion(v_img, v_stroke, target)
            total_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        print(f"Epoch {epoch+1}, Loss: {total_loss/len(dataloader):.10f}")

    torch.save(model.state_dict(), "zero_shot_baseline.pth")
    print("Modello salvato in zero_shot_baseline.pth")

if __name__ == '__main__':
    main()