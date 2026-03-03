import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from utils.split import load_samples, split_by_class
from datasets.stroke_dataset import (
    StrokeDataset,
    build_char2stroke,
    build_char_id_mapping
)
from models.zero_shot_baseline import ZeroShotBaseline
from utils.collate import collate_fn
from datasets.transforms import ResizeWithPadding
from tqdm import tqdm

def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples = load_samples(debug=True, debug_samples=10000)

    print("Sample totali:", len(samples))

    char2stroke = build_char2stroke(samples)
    char2id, id2char = build_char_id_mapping(char2stroke)
    samples = [
        s for s in tqdm(samples)
        if s["tag_code"] in char2stroke
    ]

    print("Sample validi:", len(samples))

    train_samples, test_samples, _, test_classes = split_by_class(samples)

    print(f"test classes {len(test_samples)}")

    my_transform = ResizeWithPadding.get_transform(img_size=32, num_channels=1)

    test_dataset = StrokeDataset(test_samples, char2id, char2stroke, my_transform)

    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
        collate_fn=collate_fn
    )

    model = ZeroShotBaseline(d=256).to(device)

    print("Carico il modello")

    # se hai salvato il modello:
    model.load_state_dict(torch.load("zero_shot_baseline.pth"))

    print("Ho caricato il modello")

    model.eval()

    class_embeddings = {} #carattere -> emdedding d-dimensionale

    print("Inizio costruzione del dizionario class embedding")

    with torch.no_grad():
        print(test_samples[0])
        for char in tqdm(test_samples):

            stroke_seq = char2stroke.get(char["tag_code"])
            if stroke_seq is None:
                continue

            seq = torch.tensor(stroke_seq, dtype=torch.long).unsqueeze(0).to(device) #questa trasforma la sequenza in un batch di una sequenza (B,L)
            mask = torch.ones_like(seq).float()

            v_stroke = model.stroke_encoder(seq, mask) #output di dimensione (1,d)

            class_embeddings[char["tag_code"]] = v_stroke

    print(f"class embeddings size: {len(class_embeddings)}")

    class_list = list(class_embeddings.keys())

    class_matrix = torch.cat(
        [class_embeddings[c] for c in class_list],
        dim=0
    )  # [num_test_classes, d]
    class_matrix = F.normalize(class_matrix, dim=1)

    correct = 0
    total = 0

    print("Inizio valutazione")

    with torch.no_grad():

        for images, _, _, char_ids in tqdm(test_loader):

            images = images.to(device)

            v_imgs = model.image_encoder(images)  # [B, d]
            v_imgs = F.normalize(v_imgs, dim=1)

            similarities = torch.matmul(v_imgs, class_matrix.T)

            preds = similarities.argmax(dim=1)

            for i in range(len(preds)):

                pred_char = class_list[preds[i].item()]
                true_char = id2char[char_ids[i].item()]

                if pred_char == true_char:
                    correct += 1

                total += 1

    accuracy = correct / total if total > 0 else 0.0

    print("Zero-shot accuracy:", accuracy)


if __name__ == "__main__":
    main()