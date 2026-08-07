"""
Diagnosi dell'anisotropia dello spazio delle feature dell'encoder.

Verifica tre ipotesi sulla causa dell'anisotropia osservata
(avg_other_similarity ~0.97-0.99 anche per coppie casuali):

1. "Cono positivo": le feature sono quasi tutte non-negative -> cosine
   similarity gonfiata artificialmente. Richiede il checkpoint + dataset
   per calcolare la frazione di attivazioni negative sui singoli campioni
   (i centroidi da soli non bastano: nella media, valori positivi e
   negativi si compensano e il segno del centroide non riflette il segno
   delle singole attivazioni).

2. "Rango effettivo basso": pochi assi dominano quasi tutta la varianza
   tra i centroidi -> lo spazio e' schiacciato lungo poche direzioni.
   Calcolabile direttamente dal cache dei centroidi (features_cache.pt),
   nessun bisogno di ricaricare encoder/dataset.

3. Effetto del centering: quanto migliora la separazione media (in termini
   di avg_other_similarity) se sottraiamo la direzione media comune prima
   di normalizzare. Calcolabile anch'esso dal solo cache.

Uso (solo diagnosi 2 e 3, veloce, richiede solo il cache gia' presente):
    python anisotropy_diagnosis.py --cache-dir analysis_results/feature_similarity

Uso (diagnosi completa, incluso il punto 1, richiede checkpoint e dataset):
    python anisotropy_diagnosis.py --cache-dir analysis_results/feature_similarity \
        --checkpoint experiment17_epoch1.pt --samples samples_data.pkl \
        --check-raw-negativity --sample-size 5000
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="analysis_results/feature_similarity",
        help="Directory contenente features_cache.pt prodotto da feature_similarity_analysis.py",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Dove salvare i risultati. Default: dentro --cache-dir.",
    )
    parser.add_argument(
        "--check-raw-negativity",
        action="store_true",
        help="Se passato, ricarica encoder e dataset per calcolare la vera "
             "frazione di attivazioni negative sui campioni individuali "
             "(non solo sui centroidi). Richiede --checkpoint e --samples.",
    )
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--samples", type=str, default=None)
    parser.add_argument(
        "--sample-size",
        type=int,
        default=5000,
        help="Numero di campioni da usare per il controllo di negativita' (per velocita').",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


# ---------------------------------------------------------------------
# Diagnosi 2: spettro di varianza (PCA) sui centroidi
# ---------------------------------------------------------------------

def pca_spectrum_diagnosis(sum_raw, count, output_dir):
    all_chars = list(sum_raw.keys())
    centroids = torch.stack([sum_raw[c] / count[c] for c in all_chars])  # [n_chars, D]

    # Centriamo prima della PCA (la PCA standard assume dati centrati).
    mean_vec = centroids.mean(dim=0, keepdim=True)
    centered = centroids - mean_vec

    # SVD a basso rango per lo spettro di varianza.
    q = min(100, centered.shape[0] - 1, centered.shape[1])
    U, S, V = torch.pca_lowrank(centered, q=q)

    variance = S ** 2
    variance_ratio = variance / variance.sum()
    cumulative = torch.cumsum(variance_ratio, dim=0)

    print("\n===== DIAGNOSI 2: spettro di varianza dei centroidi (PCA) =====")
    print(f"Numero di caratteri: {len(all_chars)}, dimensione feature: {centroids.shape[1]}")
    for k in [1, 2, 5, 10, 20, 50]:
        if k <= len(cumulative):
            print(f"Varianza spiegata dalle prime {k:3d} componenti: {cumulative[k-1]*100:.1f}%")

    n_components_90 = int((cumulative < 0.90).sum().item()) + 1
    n_components_95 = int((cumulative < 0.95).sum().item()) + 1
    print(f"\nComponenti necessarie per spiegare il 90% della varianza: {n_components_90}")
    print(f"Componenti necessarie per spiegare il 95% della varianza: {n_components_95}")

    if n_components_90 <= centroids.shape[1] * 0.05:
        print(
            f"-> Il 90% della varianza sta in meno del 5% delle dimensioni totali "
            f"({n_components_90}/{centroids.shape[1]}): forte indicazione di rango effettivo "
            f"basso, lo spazio e' schiacciato lungo poche direzioni dominanti."
        )
    else:
        print(
            "-> La varianza e' distribuita su un numero relativamente ampio di componenti: "
            "il rango effettivo basso non sembra essere la causa principale."
        )

    spectrum_df = pd.DataFrame({
        "component": range(1, len(variance_ratio) + 1),
        "variance_ratio": variance_ratio.numpy(),
        "cumulative_variance": cumulative.numpy(),
    })
    spectrum_df.to_csv(os.path.join(output_dir, "pca_variance_spectrum.csv"), index=False)

    return spectrum_df, mean_vec


# ---------------------------------------------------------------------
# Diagnosi 3: effetto del centering sulla separazione media
# ---------------------------------------------------------------------

def centering_effect_diagnosis(sum_raw, count, mean_vec, output_dir, n_pairs=5000, seed=42):
    all_chars = list(sum_raw.keys())
    centroids = torch.stack([sum_raw[c] / count[c] for c in all_chars])

    centroids_normed = F.normalize(centroids, dim=-1)
    centroids_centered_normed = F.normalize(centroids - mean_vec, dim=-1)

    rng = np.random.default_rng(seed)
    n_chars = len(all_chars)

    idx_a = rng.integers(0, n_chars, size=n_pairs)
    idx_b = rng.integers(0, n_chars, size=n_pairs)
    valid = idx_a != idx_b
    idx_a, idx_b = idx_a[valid], idx_b[valid]

    sims_before = F.cosine_similarity(
        centroids_normed[idx_a], centroids_normed[idx_b]
    ).numpy()
    sims_after = F.cosine_similarity(
        centroids_centered_normed[idx_a], centroids_centered_normed[idx_b]
    ).numpy()

    print("\n===== DIAGNOSI 3: effetto del centering sulla similarita' inter-classe =====")
    print(f"Coppie casuali campionate: {len(sims_before)}")
    print(f"Similarita' media PRIMA del centering : {sims_before.mean():.4f} (std {sims_before.std():.4f})")
    print(f"Similarita' media DOPO il centering    : {sims_after.mean():.4f} (std {sims_after.std():.4f})")
    print(f"Range PRIMA: [{sims_before.min():.4f}, {sims_before.max():.4f}]")
    print(f"Range DOPO : [{sims_after.min():.4f}, {sims_after.max():.4f}]")

    reduction = sims_before.mean() - sims_after.mean()
    print(f"\nRiduzione della similarita' media casuale dopo centering: {reduction:.4f}")
    if sims_after.std() > sims_before.std() * 1.5:
        print(
            "-> Il centering allarga notevolmente la dispersione delle similarita': "
            "gran parte dell'anisotropia era dovuta a una direzione comune dominante, "
            "removibile in post-processing senza toccare i pesi del modello."
        )
    else:
        print(
            "-> Il centering non cambia molto la dispersione: l'anisotropia non e' "
            "spiegata principalmente da una singola direzione comune. Il problema e' "
            "probabilmente piu' legato a come l'encoder e' addestrato (mancanza di un "
            "obiettivo esplicito di separazione tra classi) che alla sola geometria."
        )

    comparison_df = pd.DataFrame({
        "similarity_before_centering": sims_before,
        "similarity_after_centering": sims_after,
    })
    comparison_df.to_csv(os.path.join(output_dir, "centering_effect.csv"), index=False)


# ---------------------------------------------------------------------
# Diagnosi 1: frazione di attivazioni negative sui campioni reali
# ---------------------------------------------------------------------

def raw_negativity_diagnosis(checkpoint_path, samples_path, sample_size, batch_size, output_dir):
    from datasets.pickle_utils import load_samples
    from datasets.stroke_dataset import (
        StrokeDataset,
        build_char2stroke,
        build_char_id_mapping,
        filter_valid_samples,
    )
    from datasets.transforms import ResizeWithPadding
    from models.image_to_feature_encoder import Image2FeatureEncoder
    from utils.collate import collate_fn
    from utils.load_config import load_config
    from torch.utils.data import DataLoader, Subset

    # riusa la stessa logica di caricamento checkpoint di feature_similarity_analysis.py
    from feature_similarity_analysis import load_encoder_from_checkpoint

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples = load_samples(samples_path)
    char2stroke = build_char2stroke(samples)
    char2id, id2char = build_char_id_mapping(char2stroke)
    valid_samples = filter_valid_samples(samples, char2stroke)

    cfg_data = load_config("configs/data.yaml")
    img_size = cfg_data.data.img_size

    transform = ResizeWithPadding.get_transform(img_size=img_size, augment=False)
    dataset = StrokeDataset(valid_samples, char2id, char2stroke, transform)

    rng = np.random.default_rng(42)
    n = min(sample_size, len(dataset))
    subset_indices = rng.choice(len(dataset), size=n, replace=False)
    subset = Subset(dataset, subset_indices)

    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    encoder = Image2FeatureEncoder().to(device)
    encoder = load_encoder_from_checkpoint(encoder, checkpoint_path, device)
    encoder.eval()

    total_elements = 0
    negative_elements = 0
    all_values_sample = []

    with torch.no_grad():
        for images, _, _ in tqdm(loader, desc="Checking raw feature sign", unit="batch"):
            images = images.to(device)
            feats = encoder(images).mean(dim=[2, 3])  # [B, 512], stesso pooling usato altrove

            total_elements += feats.numel()
            negative_elements += (feats < 0).sum().item()

            if len(all_values_sample) < 200000:
                all_values_sample.append(feats.flatten().cpu())

    fraction_negative = negative_elements / total_elements

    print("\n===== DIAGNOSI 1: frazione di attivazioni negative (post-GAP) =====")
    print(f"Campioni usati: {n}")
    print(f"Frazione di componenti negative: {fraction_negative*100:.2f}%")

    if fraction_negative < 0.05:
        print(
            "-> Meno del 5% delle componenti e' negativo: le feature vivono quasi "
            "interamente nel 'cono positivo'. Questo e' un contributo geometrico "
            "concreto all'anisotropia osservata, indipendente dalla qualita' "
            "dell'encoder."
        )
    elif fraction_negative > 0.35:
        print(
            "-> Una frazione consistente di componenti e' negativa: l'ipotesi del "
            "cono positivo non spiega da sola l'anisotropia osservata. Il problema "
            "e' probabilmente dominato dalla mancanza di un obiettivo esplicito di "
            "separazione tra classi durante il training (Causa 2)."
        )
    else:
        print(
            "-> Frazione di componenti negative intermedia: il cono positivo e' "
            "probabilmente un contributo parziale, non l'unica causa."
        )

    all_values = torch.cat(all_values_sample)
    print(f"\nValore medio delle componenti: {all_values.mean().item():.4f}")
    print(f"Deviazione standard: {all_values.std().item():.4f}")
    print(f"Percentuale di zeri esatti (mai attivati su questo campione): "
          f"{(all_values == 0).float().mean().item()*100:.2f}%")

    pd.DataFrame({
        "fraction_negative": [fraction_negative],
        "mean_value": [all_values.mean().item()],
        "std_value": [all_values.std().item()],
        "n_samples_used": [n],
    }).to_csv(os.path.join(output_dir, "raw_negativity_check.csv"), index=False)


def main():
    args = parse_args()
    output_dir = args.output_dir or args.cache_dir
    os.makedirs(output_dir, exist_ok=True)

    cache_path = os.path.join(args.cache_dir, "features_cache.pt")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(
            f"Cache non trovata in {cache_path}. Esegui prima feature_similarity_analysis.py "
            "(senza --no-cache) cosi' viene creata."
        )

    cache = torch.load(cache_path, map_location="cpu")
    sum_raw, count = cache["sum_raw"], cache["count"]

    print(f"Checkpoint usato per il cache: {cache['checkpoint_path']}")
    print(f"Numero di caratteri nel cache: {len(sum_raw)}")

    # Diagnosi 2: spettro PCA (sempre eseguibile dal solo cache)
    spectrum_df, mean_vec = pca_spectrum_diagnosis(sum_raw, count, output_dir)

    # Diagnosi 3: effetto del centering (sempre eseguibile dal solo cache)
    centering_effect_diagnosis(sum_raw, count, mean_vec, output_dir)

    # Diagnosi 1: frazione di feature negative sui campioni reali (opzionale, piu' lenta)
    if args.check_raw_negativity:
        if not args.checkpoint or not args.samples:
            raise ValueError("--check-raw-negativity richiede --checkpoint e --samples")
        raw_negativity_diagnosis(
            args.checkpoint, args.samples, args.sample_size, args.batch_size, output_dir
        )
    else:
        print(
            "\n(Diagnosi 1 saltata: passa --check-raw-negativity --checkpoint <path> "
            "--samples <path> per calcolare la vera frazione di attivazioni negative "
            "sui campioni individuali.)"
        )

    print(f"\nRisultati salvati in: {output_dir}")


if __name__ == "__main__":
    main()
