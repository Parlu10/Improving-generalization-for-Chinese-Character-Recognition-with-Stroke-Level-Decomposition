import argparse
import os
import time
import glob
from collections import defaultdict
from tqdm import tqdm

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from datasets.stroke_dataset import (
    StrokeDataset,
    build_char2stroke,
    build_char_id_mapping,
    filter_valid_samples,
)
from datasets.transforms import ResizeWithPadding
from models.image_to_feature_encoder import Image2FeatureEncoder
from utils.collate import collate_fn
from utils.constants import VOCAB_SIZE


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare encoder feature similarity for frequently confused characters"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="experiment17_epoch1.pt",
        help="Path to a trained encoder checkpoint (.pt or .pth). Defaults to the main experiment checkpoint in the project root.",
    )
    parser.add_argument(
        "--samples",
        type=str,
        default="samples_data.pkl",
        help="Path to the pickled samples file.",
    )
    parser.add_argument(
        "--confusions",
        type=str,
        default="analysis_results/character_confusions.csv",
        help="Path to the confusion CSV produced by the analysis script.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="analysis_results/feature_similarity",
        help="Directory where CSV and plots will be written.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=30,
        help="Number of confusion pairs to analyze.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for feature extraction.",
    )
    return parser.parse_args()


def find_checkpoint(path_hint=None):
    if path_hint:
        return path_hint

    candidates = []
    for pattern in [
        "experiment*_epoch*.pt",
        "runs/experiment*_epoch*.pt",
    ]:
        candidates.extend(glob.glob(pattern))

    if not candidates:
        return None

    candidates = sorted(candidates, key=os.path.getmtime, reverse=True)
    return candidates[0]


def load_encoder_from_checkpoint(encoder, checkpoint_path, device):
    if not checkpoint_path:
        raise FileNotFoundError(
            "No checkpoint provided and none was found automatically. Pass --checkpoint <path>."
        )

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict):
        if "encoder" in checkpoint and isinstance(checkpoint["encoder"], dict):
            state_dict = checkpoint["encoder"]
        elif "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            state_dict = checkpoint["state_dict"]
        elif any(k.startswith("encoder") for k in checkpoint.keys()):
            state_dict = {k.replace("encoder.", ""): v for k, v in checkpoint.items() if k.startswith("encoder")}
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    if isinstance(state_dict, dict) and any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    if isinstance(state_dict, dict) and any(k.startswith("model.") for k in state_dict.keys()):
        state_dict = {k.replace("model.", ""): v for k, v in state_dict.items()}

    missing, unexpected = encoder.load_state_dict(state_dict, strict=False)
    print(f"Loaded encoder state; missing keys: {len(missing)}, unexpected keys: {len(unexpected)}")

    return encoder


def extract_features(dataset, encoder, id2char, device, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
    encoder.eval()

    features_by_char = defaultdict(list)

    with torch.no_grad():
        for images, _, char_ids in tqdm(loader, desc="Extracting features", unit="batch"):
            images = images.to(device)
            feats = encoder(images)

            # Flatten the full feature map to a single vector for direct similarity comparison
            feats = feats.flatten(1)
            feats = feats.cpu()

            for feat, char_id in zip(feats, char_ids):
                char = id2char[int(char_id.item())]
                features_by_char[char].append(feat)

    char_vectors = {}
    for char, vectors in features_by_char.items():
        stack = torch.stack(vectors, dim=0)
        char_vectors[char] = stack

    return char_vectors


def cosine_similarity(a, b):
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    return F.cosine_similarity(a, b, dim=-1).item()


def compute_class_centroid(vectors):
    return vectors.mean(dim=0)


def analyze_confusions(confusions_path, char_vectors, top_k):
    confusions = pd.read_csv(confusions_path)
    confusions = confusions.sort_values("count", ascending=False).head(top_k)

    rows = []
    for _, row in tqdm(confusions.iterrows(), total=len(confusions), desc="Analyzing confusions", unit="pair"):
        true_char = row["true_char"]
        pred_char = row["pred_char"]
        count = int(row["count"])

        if true_char not in char_vectors or pred_char not in char_vectors:
            continue

        true_feats = char_vectors[true_char]
        pred_feats = char_vectors[pred_char]

        true_centroid = compute_class_centroid(true_feats)
        pred_centroid = compute_class_centroid(pred_feats)

        pair_similarity = cosine_similarity(true_centroid, pred_centroid)

        # Within-class similarity for a simple context measure
        true_within = []
        for i in range(true_feats.size(0)):
            for j in range(i + 1, true_feats.size(0)):
                true_within.append(cosine_similarity(true_feats[i], true_feats[j]))

        pred_within = []
        for i in range(pred_feats.size(0)):
            for j in range(i + 1, pred_feats.size(0)):
                pred_within.append(cosine_similarity(pred_feats[i], pred_feats[j]))

        true_within_mean = sum(true_within) / len(true_within) if true_within else float("nan")
        pred_within_mean = sum(pred_within) / len(pred_within) if pred_within else float("nan")

        # Compare against the average similarity of the true class to all other classes
        other_sims = []
        for other_char, other_feats in char_vectors.items():
            if other_char in {true_char, pred_char}:
                continue
            other_centroid = compute_class_centroid(other_feats)
            other_sims.append(cosine_similarity(true_centroid, other_centroid))

        avg_other_similarity = sum(other_sims) / len(other_sims) if other_sims else float("nan")
        relative_similarity = pair_similarity - avg_other_similarity

        rows.append(
            {
                "true_char": true_char,
                "pred_char": pred_char,
                "count": count,
                "pair_similarity": pair_similarity,
                "true_within_similarity": true_within_mean,
                "pred_within_similarity": pred_within_mean,
                "avg_other_similarity": avg_other_similarity,
                "relative_similarity": relative_similarity,
            }
        )

    return pd.DataFrame(rows)


def save_outputs(df, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(os.path.join(output_dir, "confusion_feature_similarity.csv"), index=False)

    plt.figure(figsize=(10, 5))
    plt.scatter(df["count"], df["pair_similarity"], alpha=0.7)
    for _, row in df.iterrows():
        plt.text(row["count"], row["pair_similarity"], f"{row['true_char']}->{row['pred_char']}", fontsize=8, alpha=0.8)
    plt.xlabel("Confusion count")
    plt.ylabel("Feature similarity (cosine)")
    plt.title("Confusion frequency vs encoder feature similarity")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_feature_similarity.png"), dpi=300)
    plt.close()


def main():
    args = parse_args()
    start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    checkpoint_path = find_checkpoint(args.checkpoint)
    if checkpoint_path is None:
        raise FileNotFoundError("No checkpoint found. Please pass --checkpoint <path>.")

    from datasets.pickle_utils import load_samples
    samples = load_samples(args.samples)

    char2stroke = build_char2stroke(samples)
    char2id, id2char = build_char_id_mapping(char2stroke)
    valid_samples = filter_valid_samples(samples, char2stroke)

    transform = ResizeWithPadding.get_transform(augment=False)
    dataset = StrokeDataset(valid_samples, char2id, char2stroke, transform)

    encoder = Image2FeatureEncoder().to(device)
    encoder = load_encoder_from_checkpoint(encoder, checkpoint_path, device)

    char_vectors = extract_features(dataset, encoder, id2char, device, args.batch_size)

    results = analyze_confusions(args.confusions, char_vectors, args.top_k)
    save_outputs(results, args.output_dir)

    print("\nTop confusion-feature similarity results:")
    print(results.sort_values("pair_similarity", ascending=False).head(15).to_string(index=False))
    print(f"\nCompleted in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
