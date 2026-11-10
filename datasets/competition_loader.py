'''
Converte il dataset della competizione (data/competition-gnt) in un pickle.

Salva data/competition_samples.pkl con lo stesso schema di samples_data.pkl
(lista di dict {"tag_code", "width", "height", "image"}). Non sostituisce i
dataset esistenti: è un dataset aggiuntivo, con writer diversi da quelli di
HWDB/Gnt1.1, pensato per essere usato solo in fase di test.

Uso (dalla root del progetto):
    python -m datasets.competition_loader
'''

import os

from .gnt_parser import get_gnt_files, read_multiple_gnt, find_distributions
from .pickle_utils import save_samples
from .stroke_dataset import load_stroke_file


def main():
    base_path = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_path, '..', 'data', 'competition-gnt')

    gnt_files = sorted(get_gnt_files([data_dir]))
    if not gnt_files:
        print(f"Nessun file .gnt trovato in {data_dir}")
        return

    print(f"Trovati {len(gnt_files)} file .gnt")

    samples = read_multiple_gnt(gnt_files)

    distribution = find_distributions(samples)

    print(f"\nNumero totale di campioni: {len(samples)}")
    print(f"Numero di classi distinte: {len(distribution)}")

    stroke_path = os.path.join(base_path, '..', 'data', 'decompose-stroke-3755.txt')
    char2stroke_full = load_stroke_file(stroke_path)

    missing = sorted(set(distribution) - set(char2stroke_full))
    if missing:
        print(f"ATTENZIONE: {len(missing)} caratteri senza decomposizione stroke "
              f"(verranno scartati da filter_valid_samples), primi: {missing[:10]}")
    else:
        print("Tutti i caratteri hanno una decomposizione stroke")

    save_samples(samples, filename="competition_samples.pkl")


if __name__ == "__main__":
    main()
