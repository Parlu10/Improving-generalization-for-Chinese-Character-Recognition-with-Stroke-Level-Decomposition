from datetime import datetime
import os
import pickle
import pandas as pd
import torch
import numpy as np
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm import tqdm
from rapidfuzz.distance import Levenshtein
from datasets.pickle_utils import load_samples
from datasets.stroke_dataset import (
    StrokeDataset,
    build_char2stroke,
    build_char_id_mapping,
    build_confusable_set,
    build_lexicon,
    filter_valid_samples
)
from datasets.transforms import ResizeWithPadding
from models.image_to_feature_encoder import Image2FeatureEncoder
from models.feature_to_stroke_decoder import FeatureToStrokeDecoder
from utils.load_config import load_config
from utils.split import load_split, get_split_path
from utils.collate import collate_fn
from utils.results_logger import (
    save_inference_summary,
    save_confusion_matrix,
    save_length_stats,
    save_predictions
)
from utils.constants import PAD, EOS, SOS, VOCAB_SIZE, STROKE_NAMES
import argparse

#NOTE: this file can be executed after train.py and generate_support_samples

def load_model(device, cfg_model, checkpoint_path="stroke_model.pt"):

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    encoder = Image2FeatureEncoder().to(device)
    encoder.load_state_dict(checkpoint["encoder"])

    decoder_kwargs = checkpoint.get("decoder_config", None)
    if decoder_kwargs is None:
        decoder_kwargs = vars(cfg_model.decoder)
    decoder = FeatureToStrokeDecoder(**decoder_kwargs).to(device)
    decoder.load_state_dict(checkpoint["decoder"])

    encoder.eval()
    decoder.eval()

    return encoder, decoder

## Lexicon Rectification

def rectify_sequence(pred_seq, lexicon):
    key = tuple(pred_seq)

    if key in lexicon:
        return key

    best_seq = None
    best_dist = float("inf")

    for lex_seq in lexicon.keys():
        dist = Levenshtein.distance(pred_seq, list(lex_seq))

        if dist < best_dist:
            best_dist = dist
            best_seq = lex_seq

    return best_seq

def cosine_similarity(f1, f2):
    f1 = F.normalize(f1, dim=-1)
    f2 = F.normalize(f2, dim=-1)
    return (f1 * f2).sum(dim=-1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True,
                         help="Path al checkpoint da valutare, es. checkpoints/experiment12_epoch3.pt")
    parser.add_argument("--samples", type=str, default="samples_data.pkl",
                         help="Nome del file pkl in data/ da cui caricare i campioni "
                              "(es. samples_data.pkl, competition_samples.pkl)")
    parser.add_argument("--split-mode", type=str, default=None,
                         choices=["random", "paper"],
                         help="Override split.mode in configs/data.yaml (random | paper)")
    parser.add_argument("--split-m", type=int, default=None,
                         help="Override split.paper.m in configs/data.yaml (only used in paper mode)")
    parser.add_argument("--split-path", type=str, default=None,
                         help="Override the split file path (e.g. data/icdar2013_split.pt)")
    args = parser.parse_args()

    cfg_data = load_config("configs/data.yaml")
    cfg_model = load_config("configs/model.yaml")

    if args.split_mode is not None:
        cfg_data.split.mode = args.split_mode
    if args.split_m is not None:
        if cfg_data.split.mode != "paper":
            raise ValueError("--split-m richiede --split-mode paper")
        cfg_data.split.paper.m = args.split_m

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    encoder, decoder = load_model(device, cfg_model, checkpoint_path=args.checkpoint)

    samples = load_samples(args.samples)

    char2stroke = build_char2stroke(samples)
    char2id, id2char = build_char_id_mapping(char2stroke)
    samples = filter_valid_samples(samples, char2stroke)
    lexicon = build_lexicon(char2stroke)
    confutable = build_confusable_set(lexicon)

    ##Support Samples##

    ambiguous_chars = set()

    for seq in confutable:
        for c in lexicon[seq]:
            ambiguous_chars.add(c)

    with open("support_features.pkl", "rb") as f:
        support_features = pickle.load(f)

    for char in support_features:
        for font_name in support_features[char]:
            support_features[char][font_name] = support_features[char][font_name].to(device)

    # Select a single font for resolving ambiguous candidates
    ref_font = cfg_model.inference.ambiguous.support_font
    if support_features:
        first = next(iter(support_features))
        available = list(support_features[first].keys())
        if ref_font not in available:
            raise ValueError(
                f"support_font '{ref_font}' not found in support_features.pkl. Available: {available}"
            )

    # mapping char → index
    #char2idx = {c: i for i, c in enumerate(ambiguous_chars)}
    #idx2char = {i: c for c, i in char2idx.items()}
#
    ## tensor globale
    #support_matrix = torch.stack([
    #    support_features[c]
    #    for c in ambiguous_chars
    #]).to(device)

    split_path = args.split_path or get_split_path(cfg_data)
    _, _, test_classes = load_split(split_path)

    test_samples = [
        s for s in samples
        if s["tag_code"] in test_classes
    ]

    img_size = cfg_data.data.img_size
    transform = ResizeWithPadding.get_transform(img_size=img_size)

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

    total = 0

    stroke_correct = 0
    rectified_correct = 0
    char_correct = 0

    amb_total = 0
    amb_correct = 0

    maxlen_hits = 0
    pred_lengths = []
    gt_lengths = []
    total_edit_distance = 0
    prefix_correct = 0
    prefix_tokens = 0
    total_gt_tokens = 0

    length_stats = {
        "1-5":   {"correct": 0, "total": 0},
        "6-10":  {"correct": 0, "total": 0},
        "11-15": {"correct": 0, "total": 0},
        "16+":   {"correct": 0, "total": 0},
    }

    confusion = np.zeros((VOCAB_SIZE, VOCAB_SIZE), dtype=np.int64)

    prediction_rows = []

    candidate_rows = []

    with torch.no_grad():
        for images, strokes, labels in tqdm(test_loader):
            images = images.to(device)

            features = encoder(images)

            pred_sequences = decoder.generate(features, max_len=cfg_model.decoder.max_len)

            features = features.mean(dim=[2,3])
            features = F.normalize(features, dim=-1)

            for i in range(len(pred_sequences)):
                true_seq = strokes[i].tolist()
                true_seq = [t for t in true_seq if t != PAD and t != EOS]

                pred = pred_sequences[i]

                if len(pred) >= len(true_seq):
                    if pred[:len(true_seq)] == true_seq:
                        prefix_correct += 1 

                correct_prefix_len = 0

                for gt_tok, pred_tok in zip(true_seq, pred):
                    if gt_tok == pred_tok:
                        correct_prefix_len += 1
                    else:
                        break
                    
                prefix_tokens += correct_prefix_len
                total_gt_tokens += len(true_seq)

                ed = Levenshtein.distance(pred, true_seq)
                total_edit_distance += ed

                max_len = max(len(true_seq), len(pred))

                gt_aligned = true_seq + [PAD] * (max_len - len(true_seq))
                pred_aligned = pred + [PAD] * (max_len - len(pred))

                for gt_tok, pred_tok in zip(gt_aligned, pred_aligned):
                    confusion[gt_tok, pred_tok] += 1

                rectified = rectify_sequence(pred, lexicon)
                chars = lexicon[rectified]

                true_char = id2char[labels[i].item()]

                length = len(true_seq)

                if length <= 5:
                    bucket = "1-5"
                elif length <= 10:
                    bucket = "6-10"
                elif length <= 15:
                    bucket = "11-15"
                else:
                    bucket = "16+"

                if pred == true_seq:
                    stroke_correct += 1

                if list(rectified) == true_seq:
                    rectified_correct += 1

                if rectified in confutable:
                    F_input = features[i]
                    scores = []

                    for c in chars:
                        f_c = support_features[c][ref_font]
                        scores.append(torch.dot(F_input, f_c))

                    scores = torch.stack(scores)
                    best_idx = scores.argmax().item()
                    final_char = chars[best_idx]

                else:
                    final_char = chars[0]
                    scores = torch.ones(len(chars))

                if final_char == true_char:
                    char_correct += 1

                if len(chars) > 1:
                    amb_total += 1
                    if final_char == true_char:
                        amb_correct += 1

                if len(pred) == cfg_model.decoder.max_len:
                    maxlen_hits += 1

                pred_lengths.append(len(pred))
                gt_lengths.append(len(true_seq))   

                if final_char == true_char:
                    length_stats[bucket]["correct"] += 1

                prediction_rows.append({
                    "true_char": true_char,
                    "pred_char": final_char,
                    "correct": int(final_char == true_char),
                    "gt_seq": " ".join(map(str, true_seq)),
                    "pred_seq": " ".join(map(str, pred)),
                    "rectified_seq": " ".join(map(str, rectified)),
                    "gt_len": len(true_seq),
                    "pred_len": len(pred),
                    "candidate_count": len(chars)
                })
 
                total += 1
                length_stats[bucket]["total"] += 1

                # ---------------------------------------------------------
                # Candidate analysis
                # ---------------------------------------------------------

                # Ordina candidati e score dal migliore al peggiore
                ranking = sorted(
                    zip(chars, scores),
                    key=lambda x: x[1],
                    reverse=True
                )

                sorted_chars = [c for c, _ in ranking]
                sorted_scores = [float(s) for _, s in ranking]

                try:
                    gt_rank = sorted_chars.index(true_char) + 1
                except ValueError:
                    gt_rank = -1

                candidate_rows.append({
                
                    "true_char": true_char,
                    "pred_char": final_char,
                    "correct": int(final_char == true_char),

                    "gt_seq": " ".join(map(str, true_seq)),
                    "pred_seq": " ".join(map(str, pred)),
                    "rectified_seq": " ".join(map(str, rectified)),

                    "gt_len": len(true_seq),
                    "pred_len": len(pred),

                    "candidate_count": len(chars),

                    "gt_in_candidates": int(true_char in chars),

                    "gt_rank": gt_rank,

                    "candidates": ";".join(sorted_chars),

                    "scores": ";".join(
                        f"{s:.6f}"
                        for s in sorted_scores
                    )
                })

                #print("Predicted seq :", pred)
                #print("Rectified seq :", list(rectified))
                #print("Candidates    :", chars)
                #print("Final char    :", final_char)
                #print("True char     :", true_char)
                #print("Correct       :", final_char == true_char)
                #print("---")

    stroke_acc = stroke_correct / total
    rectified_acc = rectified_correct / total
    char_acc = char_correct / total
    mean_edit_distance = total_edit_distance / total
    prefix_acc = prefix_correct / total
    prefix_token_acc = prefix_tokens / total_gt_tokens

    print("\n===== RESULTS =====")
    print(f"Raw Sequence Accuracy        : {stroke_acc:.4f}")
    print(f"Rectified Accuracy           : {rectified_acc:.4f}")
    print(f"Character Accuracy           : {char_acc:.4f}")
    print(f"Correct Prefix Tokens        : {prefix_token_acc:.4f}")
    #print(f"Number of maxlen hits        : {maxlen_hits / total }%")
    print(f"Average length of gt         : {np.mean(gt_lengths)}")
    print(f"Average length of predictions: {np.mean(pred_lengths)}")
    print(f"Mean Edit Distance           : {mean_edit_distance:.4f}")
    print(f"Prefix Accuracy              : {prefix_acc:.4f}")

    token_names = STROKE_NAMES

    print("\n===== STROKE CONFUSION MATRIX =====")
    print("rows = GT, cols = PRED\n")

    for gt in range(1, 6):

        row = []

        for pred in range(1, 6):
            row.append(f"{confusion[gt,pred]:6d}")

        print(
            f"{token_names[gt]:>6} : "
            + " ".join(row)
        )

    print("\n===== ACCURACY BY STROKE LENGTH =====")
    for bucket, stats in length_stats.items():
        total_bucket = stats["total"]
    
        if total_bucket == 0:
            continue
        
        acc = stats["correct"] / total_bucket
    
        print(
            f"{bucket:>5} strokes : "
            f"{acc:.4f} "
            f"({stats['correct']}/{total_bucket})"
        )


    if amb_total > 0:
        amb_acc = amb_correct / amb_total
        print(f"Ambiguous Accuracy  : {amb_acc:.4f}")


    save_inference_summary(
        char_acc=char_acc,
        rectified_acc=rectified_acc,
        raw_seq_acc=stroke_acc,
        amb_acc=amb_acc if amb_total > 0 else "",
        maxlen_hits=maxlen_hits,
        total=total,
        pred_lengths=pred_lengths,
        gt_lengths=gt_lengths,
        mean_edit_distance=mean_edit_distance
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    save_length_stats(length_stats)

    save_confusion_matrix(
        confusion,
        output_file=f"stroke_confusion_matrix{timestamp}.csv"
    )

    save_predictions(prediction_rows, f"predictions{timestamp}.csv")

    candidate_csv = os.path.join(
        "results/",
        f"candidate_analysis{timestamp}.csv"
    )
    
    pd.DataFrame(candidate_rows).to_csv(
        candidate_csv,
        index=False
    )
    
    print("Saved candidate analysis to:", candidate_csv)
    
                    

if __name__ == "__main__":
    main()