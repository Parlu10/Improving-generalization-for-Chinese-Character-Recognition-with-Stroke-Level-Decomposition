import os
import pickle
from PIL import Image, ImageDraw, ImageFont
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from datasets.stroke_dataset import (
    build_lexicon,
    build_confusable_set,
    load_stroke_file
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

def render_char(char, font_path, img_size=32, margin=0.05, work_scale=4):
    """
    Render `char` so that its ink always fits the canvas (no clipping, any font).

    1. Draw on a large working canvas with generous padding, so the glyph can
       never be cut by the border whatever the font metrics are.
    2. Crop to the tight bounding box of the ink.
    3. Fit the longest side to img_size * (1 - 2 * margin), keep the aspect
       ratio and centre it (same logic as ResizeWithPadding on real images).
    """
    work_size = img_size * work_scale
    pad = work_size // 2
    canvas_size = work_size + 2 * pad

    img = Image.new("L", (canvas_size, canvas_size), color=255)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, work_size)
    draw.text((pad, pad), char, fill=0, font=font)

    # tight bounding box of every pixel that is not pure background
    ink = img.point(lambda p: 255 if p < 250 else 0)
    bbox = ink.getbbox()
    if bbox is None:
        raise ValueError(f"empty glyph for {char!r} in {font_path}")
    glyph = img.crop(bbox)

    # fit the longest side, keeping the aspect ratio
    target = int(round(img_size * (1 - 2 * margin)))
    w, h = glyph.size
    scale = target / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    glyph = glyph.resize((new_w, new_h), Image.LANCZOS)

    out = Image.new("L", (img_size, img_size), color=255)
    out.paste(glyph, ((img_size - new_w) // 2, (img_size - new_h) // 2))

    return np.array(out)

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
    # Il charset degli ambigui e' quello canonico delle 3.755 classi
    # (file decompose), non quello derivato dai sample HWDB: cosi' anche i
    # caratteri assenti da HWDB ma presenti nel test set ICDAR (es. 矽)
    # ottengono le loro support features.
    char2stroke = load_stroke_file("data/decompose-stroke-3755.txt")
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