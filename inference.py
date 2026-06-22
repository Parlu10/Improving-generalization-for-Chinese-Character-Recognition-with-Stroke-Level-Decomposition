import pickle
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm import tqdm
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
from models.feature_to_stroke_decoder import (
    FeatureToStrokeDecoder,
    feature2sequence
)
from utils.load_config import load_config
from utils.split import load_split
from utils.collate import collate_fn

#NOTE: this file can be executed after train.py and generate_support_samples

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

    for step in range(max_len):

        logits = decoder(generated, memory)
    
        if step == 0:
            probs = torch.softmax(logits[0, -1], dim=0)
    
            print("\n=== FIRST TOKEN ===")
            print("argmax =", probs.argmax().item())
    
            for i, p in enumerate(probs):
                print(f"token {i}: {p.item():.4f}")
    
        next_token = logits[:, -1, :].argmax(dim=-1)
    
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

## Lexicon Rectification

def edit_distance(seq1, seq2):
    m, n = len(seq1), len(seq2)

    dp = [[0]*(n+1) for _ in range(m+1)]

    for i in range(m+1):
        dp[i][0] = i
    for j in range(n+1):
        dp[0][j] = j

    for i in range(1, m+1):
        for j in range(1, n+1):

            if seq1[i-1] == seq2[j-1]:
                cost = 0
            else:
                cost = 1

            dp[i][j] = min(
                dp[i-1][j] + 1,      # delete
                dp[i][j-1] + 1,      # insert
                dp[i-1][j-1] + cost  # replace
            )

    return dp[m][n]

def rectify_sequence(pred_seq, lexicon):

    key = tuple(pred_seq)

    if key in lexicon:
        return key

    best_seq = None
    best_dist = float("inf")

    for lex_seq in lexicon.keys():
        dist = edit_distance(pred_seq, list(lex_seq))

        if dist < best_dist:
            best_dist = dist
            best_seq = lex_seq

    return best_seq

def cosine_similarity(f1, f2):
    f1 = F.normalize(f1, dim=-1)
    f2 = F.normalize(f2, dim=-1)
    return (f1 * f2).sum(dim=-1)

def main():

    cfg_data = load_config("configs/data.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    encoder, decoder = load_model(device)

    samples = load_samples()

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
        support_features[char]["simsun"] = support_features[char]["simsun"].to(device)
        support_features[char]["simfang"] = support_features[char]["simfang"].to(device)

    # mapping char → index
    #char2idx = {c: i for i, c in enumerate(ambiguous_chars)}
    #idx2char = {i: c for c, i in char2idx.items()}
#
    ## tensor globale
    #support_matrix = torch.stack([
    #    support_features[c]
    #    for c in ambiguous_chars
    #]).to(device)

    _, _, test_classes = load_split(cfg_data.split.split_path)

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

    total = 0

    stroke_correct = 0
    rectified_correct = 0
    char_correct = 0

    amb_total = 0
    amb_correct = 0

    with torch.no_grad():
        for images, strokes, labels in tqdm(test_loader):
            images = images.to(device)

            pred_sequences = generate_sequence_batch(
                encoder,
                decoder,
                images,
                device
            )

            features = encoder(images)
            features = features.mean(dim=[2,3])
            features = F.normalize(features, dim=-1)

            for i in range(len(pred_sequences)):
                true_seq = strokes[i].tolist()
                true_seq = [t for t in true_seq if t != PAD and t != EOS]

                pred = pred_sequences[i]
                rectified = rectify_sequence(pred, lexicon)
                chars = lexicon[rectified]

                true_char = id2char[labels[i].item()]

                if pred == true_seq:
                    stroke_correct += 1

                if list(rectified) == true_seq:
                    rectified_correct += 1

                if rectified in confutable:
                    F_input = features[i]
                    scores = []

                    for c in chars:
                        feat1 = support_features[c]["simsun"]
                        feat2 = support_features[c]["simfang"]
                    
                        s1 = torch.dot(F_input, feat1)     
                        s2 = torch.dot(F_input, feat2)
                        score = (s1 + s2) / 2
                        scores.append(score)
                    
                    scores = torch.stack(scores)           
                    best_idx = scores.argmax().item()
                    final_char = chars[best_idx]

                else:
                    final_char = chars[0]

                if final_char == true_char:
                    char_correct += 1

                if len(chars) > 1:
                    amb_total += 1
                    if final_char == true_char:
                        amb_correct += 1

                total += 1

                print("Predicted seq :", pred)
                print("Rectified seq :", list(rectified))
                print("Candidates    :", chars)
                print("Final char    :", final_char)
                print("---")

    stroke_acc = stroke_correct / total
    rectified_acc = rectified_correct / total
    char_acc = char_correct / total

    print("\n===== RESULTS =====")
    print(f"Stroke Accuracy     : {stroke_acc:.4f}")
    print(f"Rectified Accuracy  : {rectified_acc:.4f}")
    print(f"Character Accuracy  : {char_acc:.4f}")

    if amb_total > 0:
        amb_acc = amb_correct / amb_total
        print(f"Ambiguous Accuracy  : {amb_acc:.4f}")

                

if __name__ == "__main__":
    main()