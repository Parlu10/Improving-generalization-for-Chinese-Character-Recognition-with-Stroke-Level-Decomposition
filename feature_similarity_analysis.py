import argparse
import gc
import os
import time
import glob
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
        "--plot-top-k",
        type=int,
        default=50,
        help="Number of top confusion pairs to label on the scatter plot.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for feature extraction.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Force re-extraction even if a feature cache exists.",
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


def extract_class_stats(dataset, encoder, id2char, device, batch_size):
    cuda = device.type == "cuda"
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=cuda,
    )

    encoder.eval()

    sum_raw = {}
    sum_norm = {}
    count = {}

    with torch.no_grad():
        for images, _, char_ids in tqdm(loader, desc="Extracting features", unit="batch"):
            images = images.to(device)
            feats = encoder(images).mean(dim=[2, 3])
            feats_norm = F.normalize(feats, dim=-1)

            for char_id in char_ids.unique():
                mask = char_ids == char_id
                char = id2char[int(char_id.item())]
                batch_sum = feats[mask].sum(dim=0)
                batch_norm = feats_norm[mask].sum(dim=0)
                n = mask.sum().item()

                if char in sum_raw:
                    sum_raw[char] += batch_sum
                    sum_norm[char] += batch_norm
                    count[char] += n
                else:
                    sum_raw[char] = batch_sum
                    sum_norm[char] = batch_norm
                    count[char] = n

    sum_raw = {k: v.cpu() for k, v in sum_raw.items()}
    sum_norm = {k: v.cpu() for k, v in sum_norm.items()}

    return sum_raw, sum_norm, count


def analyze_confusions(confusions_path, sum_raw, sum_norm, count):
    confusions = pd.read_csv(confusions_path)
    confusions = confusions.sort_values("count", ascending=False)

    all_chars = list(sum_raw.keys())
    centroids = torch.stack([sum_raw[c] / count[c] for c in all_chars])
    centroids_normed = F.normalize(centroids, dim=-1)
    char_to_idx = {c: i for i, c in enumerate(all_chars)}

    rows = []
    for _, row in tqdm(confusions.iterrows(), total=len(confusions), desc="Analyzing confusions", unit="pair"):
        true_char = row["true_char"]
        pred_char = row["pred_char"]
        confusion_count = int(row["count"])

        if true_char not in count or pred_char not in count:
            continue

        true_idx = char_to_idx[true_char]
        pred_idx = char_to_idx[pred_char]

        true_centroid = centroids_normed[true_idx].unsqueeze(0)
        pred_centroid = centroids_normed[pred_idx].unsqueeze(0)

        pair_similarity = F.cosine_similarity(true_centroid, pred_centroid).item()

        n_true = count[true_char]
        true_within_mean = ((sum_norm[true_char].norm().item() ** 2 - n_true)
                            / (n_true * (n_true - 1))) if n_true >= 2 else float("nan")

        n_pred = count[pred_char]
        pred_within_mean = ((sum_norm[pred_char].norm().item() ** 2 - n_pred)
                            / (n_pred * (n_pred - 1))) if n_pred >= 2 else float("nan")

        mask = torch.ones(len(all_chars), dtype=torch.bool)
        mask[true_idx] = False
        mask[pred_idx] = False
        other_sims = F.cosine_similarity(true_centroid, centroids_normed[mask])
        avg_other_similarity = other_sims.mean().item()

        relative_similarity = pair_similarity - avg_other_similarity

        rows.append(
            {
                "true_char": true_char,
                "pred_char": pred_char,
                "count": confusion_count,
                "pair_similarity": pair_similarity,
                "true_within_similarity": true_within_mean,
                "pred_within_similarity": pred_within_mean,
                "avg_other_similarity": avg_other_similarity,
                "relative_similarity": relative_similarity,
            }
        )

    return pd.DataFrame(rows)


def save_outputs(df, output_dir, plot_top_k):
    import matplotlib.font_manager as fm

    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(os.path.join(output_dir, "confusion_feature_similarity.csv"), index=False)

    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    fm.fontManager.addfont(font_path)
    plt.rcParams["font.family"] = "Noto Sans CJK JP"

    plt.figure(figsize=(10, 5))
    plt.scatter(df["count"], df["pair_similarity"], alpha=0.3, s=10)
    labeled = df.nlargest(plot_top_k, "pair_similarity")
    for _, row in labeled.iterrows():
        plt.text(row["count"], row["pair_similarity"], f"{row['true_char']}->{row['pred_char']}", fontsize=6, alpha=0.8)
    plt.xlabel("Confusion count")
    plt.ylabel("Feature similarity (cosine)")
    plt.title(f"Confusion frequency vs encoder feature similarity (top {plot_top_k} labeled)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_feature_similarity.png"), dpi=300)
    plt.close()


def load_or_extract_features(args, device, checkpoint_path):
    cache_path = os.path.join(args.output_dir, "features_cache.pt")

    if not args.no_cache and os.path.exists(cache_path):
        cache = torch.load(cache_path, map_location="cpu")
        if cache["checkpoint_path"] == checkpoint_path and cache["samples_path"] == args.samples:
            print(f"Loading cached features from {cache_path}")
            return cache["sum_raw"], cache["sum_norm"], cache["count"]
        print("Cache is stale (checkpoint or samples changed), re-extracting...")

    from datasets.pickle_utils import load_samples
    samples = load_samples(args.samples)

    char2stroke = build_char2stroke(samples)
    char2id, id2char = build_char_id_mapping(char2stroke)
    valid_samples = filter_valid_samples(samples, char2stroke)

    transform = ResizeWithPadding.get_transform(augment=False)
    dataset = StrokeDataset(valid_samples, char2id, char2stroke, transform)

    encoder = Image2FeatureEncoder().to(device)
    encoder = load_encoder_from_checkpoint(encoder, checkpoint_path, device)

    sum_raw, sum_norm, count = extract_class_stats(dataset, encoder, id2char, device, args.batch_size)

    del samples, valid_samples, dataset
    gc.collect()

    os.makedirs(args.output_dir, exist_ok=True)
    torch.save({
        "sum_raw": sum_raw,
        "sum_norm": sum_norm,
        "count": count,
        "checkpoint_path": checkpoint_path,
        "samples_path": args.samples,
    }, cache_path)
    print(f"Features cached to {cache_path}")

    return sum_raw, sum_norm, count


def main():
    args = parse_args()
    start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    checkpoint_path = find_checkpoint(args.checkpoint)
    if checkpoint_path is None:
        raise FileNotFoundError("No checkpoint found. Please pass --checkpoint <path>.")

    sum_raw, sum_norm, count = load_or_extract_features(args, device, checkpoint_path)

    results = analyze_confusions(args.confusions, sum_raw, sum_norm, count)
    save_outputs(results, args.output_dir, args.plot_top_k)

    print("\nTop confusion-feature similarity results:")
    print(results.sort_values("pair_similarity", ascending=False).head(15).to_string(index=False))
    print(f"\nCompleted in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
