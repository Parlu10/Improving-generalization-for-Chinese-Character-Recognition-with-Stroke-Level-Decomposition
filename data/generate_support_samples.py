import os
import pickle
from PIL import Image, ImageDraw, ImageFont
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from datasets.pickle_utils import load_samples
from datasets.stroke_dataset import (
    build_char2stroke,
    build_lexicon,
    build_confusable_set,
    filter_valid_samples
)

from models.image_to_feature_encoder import Image2FeatureEncoder
from utils.load_config import load_config

#NOTE: execute from the root folder python -m data.generate_support_samples


# ------------------------
# CONFIG
# ------------------------

#CHECKPOINT = "experiment12_epoch1.pt"

OUTPUT_FILE = "support_features.pkl"


# ------------------------
# LOAD ENCODER
# ------------------------

def load_encoder(device, checkpoint_path):

    encoder = Image2FeatureEncoder().to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    encoder.load_state_dict(checkpoint["encoder"])
    encoder.eval()

    return encoder


# ------------------------
# RENDER CHARACTER
# ------------------------

def render_char(char, font_path, img_size=32):
    img = Image.new("L", (img_size, img_size), color=255)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, img_size)
    bbox = draw.textbbox((0, 0), char, font=font)

    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]

    x = (img_size - w) // 2
    y = (img_size - h) // 2
    
    draw.text((x, y), char, fill=0, font=font)
    return np.array(img)


# ------------------------
# EXTRACT FEATURE
# ------------------------

def extract_feature(encoder, image, device):

    tensor = (
        torch.tensor(image, dtype=torch.float32)
        .unsqueeze(0)
        .unsqueeze(0)
        .to(device)
        / 255.0
    )

    tensor = (tensor - 0.5) / 0.5

    with torch.no_grad():

        feat = encoder(tensor)
        # global average pooling
        feat = feat.mean(dim=[2, 3])
        feat = F.normalize(feat, dim=-1)

    return feat.squeeze(0).cpu()



def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True,
                         help="Path al checkpoint da cui estrarre l'encoder, es. checkpoints/experiment12_epoch3.pt")
    args = parser.parse_args()


    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    print("Device:", device)

    cfg_data = load_config("configs/data.yaml")
    cfg_model = load_config("configs/model.yaml")
    img_size = cfg_data.data.img_size
    fonts = vars(cfg_model.synthetic.fonts)

    selected_fonts = vars(cfg_model.inference.ambiguous).get("support_fonts")
    if selected_fonts:
        fonts = {n: p for n, p in fonts.items() if n in selected_fonts}

    print("Font usati:", list(fonts.keys()))

    encoder = load_encoder(device, args.checkpoint)
    samples = load_samples()
    char2stroke = build_char2stroke(samples)
    samples = filter_valid_samples(samples, char2stroke)
    lexicon = build_lexicon(char2stroke)
    confusable = build_confusable_set(lexicon)
    ambiguous_chars = set()

    for seq in confusable:
        for c in lexicon[seq]:
            ambiguous_chars.add(c)

    print("Numero caratteri ambigui:", len(ambiguous_chars))

    support_features = {}

    for i, char in enumerate(sorted(ambiguous_chars)):
        try:
            feats = {}
            for font_name, font_path in fonts.items():
                img = render_char(char, font_path, img_size=img_size)
                feats[font_name] = extract_feature(encoder, img, device)

            support_features[char] = feats

        except Exception as e:
            print(f"Error with '{char}':", e)

        if (i + 1) % 100 == 0:
            print(f"{i+1}/{len(ambiguous_chars)}")

    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(support_features, f)

    print(f"Saved in {OUTPUT_FILE}")


if __name__ == "__main__":
    main()