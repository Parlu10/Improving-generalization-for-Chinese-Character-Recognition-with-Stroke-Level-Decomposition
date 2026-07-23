import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from utils.load_config import load_config
from utils.split import load_split, split_by_class
from datasets.pickle_utils import load_samples
from datasets.stroke_dataset import (
    StrokeDataset,
    build_char2stroke,
    build_char_id_mapping,
    filter_valid_samples
)
from models.zero_shot_baseline import ZeroShotBaseline
from utils.collate import collate_baseline
from datasets.transforms import ResizeWithPadding
from tqdm import tqdm

def main():

    cfg = load_config("configs/baseline.yaml")
    cfg_data = load_config("configs/data.yaml")

    img_size = cfg_data.data.img_size

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if cfg.test.debug:
        samples = load_samples(debug=cfg.test.debug, debug_samples=cfg.test.debug_samples)
    else:
        samples = load_samples()
    
    print("Sample totali:", len(samples))

    char2stroke = build_char2stroke(samples)
    char2id, id2char = build_char_id_mapping(char2stroke)
    samples = filter_valid_samples(samples, char2stroke)

    print("Sample validi:", len(samples))

    _, test_classes = load_split(cfg_data.split.split_path)

    test_samples = [
        s for s in samples
        if s["tag_code"] in test_classes
    ]

    print(f"test classes {len(test_samples)}")

    my_transform = ResizeWithPadding.get_transform(img_size=img_size)

    test_dataset = StrokeDataset(test_samples, char2id, char2stroke, my_transform)

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        collate_fn=collate_baseline
    )

    model = ZeroShotBaseline(d=cfg.embedding_dim).to(device)

    # se hai salvato il modello:
    model.load_state_dict(torch.load(cfg.saved_model, map_location=device, weights_only=True))

    model.eval()

    class_embeddings = {} #carattere (classe) -> embedding d-dimensionale

    with torch.no_grad():
        for char in tqdm(test_classes):

            stroke_seq = char2stroke.get(char)
            if stroke_seq is None:
                continue

            seq = torch.tensor(stroke_seq, dtype=torch.long).unsqueeze(0).to(device) #questa trasforma la sequenza in un batch di una sequenza (B,L)
            mask = torch.ones_like(seq).float()

            v_stroke = model.stroke_encoder(seq, mask) #output di dimensione (1,d)

            class_embeddings[char] = v_stroke

    print(f"class embeddings size: {len(class_embeddings)}")

    class_list = list(class_embeddings.keys())

    class_matrix = torch.cat(
        [class_embeddings[c] for c in class_list],
        dim=0
    )  # [num_test_classes, d]
    class_matrix = F.normalize(class_matrix, dim=1)

    correct = 0
    total = 0

    with torch.no_grad():

        for images, _, _, char_ids in tqdm(test_loader):

            images = images.to(device)

            v_imgs = model.image_encoder(images)  # [B, d]
            v_imgs = F.normalize(v_imgs, dim=1)

            similarities = torch.matmul(v_imgs, class_matrix.T)

            preds = similarities.argmax(dim=1)

            for i in range(len(preds)): #predizioni per ogni elemento del batch

                pred_char = class_list[preds[i].item()]
                true_char = id2char[char_ids[i].item()]

                if pred_char == true_char:
                    correct += 1

                total += 1

    print(torch.var(class_matrix, dim=0).mean())

    print(class_matrix[:5])

    accuracy = correct / total if total > 0 else 0.0

    print("Zero-shot accuracy:", accuracy)


if __name__ == "__main__":
    main()