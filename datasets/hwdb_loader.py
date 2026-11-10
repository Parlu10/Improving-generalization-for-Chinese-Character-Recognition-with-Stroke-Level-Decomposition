'''
Questo file ha come scopo quello di importare semplicemente il dataset
facendo delle analisi preliminari su di esso.
Il Database verrà salvato nel file pickle per poterlo aprire direttamente da lì.

Il parsing dei file .gnt è in gnt_parser.py.
Nota: eseguire da dentro questa cartella (`python hwdb_loader.py`).
'''

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

from gnt_parser import get_gnt_files, read_multiple_gnt, find_distributions
from pickle_utils import save_samples


def set_chinese_font():
    """Imposta automaticamente un font CJK disponibile nel sistema."""
    preferred_fonts = [
        'Microsoft YaHei',
        'SimHei',               
        'PingFang SC',          
        'Noto Sans CJK SC',     
        'Noto Serif CJK JP',
        'WenQuanYi Zen Hei'    
    ]
    
    available_fonts = {f.name for f in fm.fontManager.ttflist}
    
    for font in preferred_fonts:
        if font in available_fonts:
            plt.rcParams['font.family'] = 'sans-serif'
            plt.rcParams['font.sans-serif'] = [font]
            print(f"Font selezionato: {font}")
            return
    
    print("Nessun font CJK trovato. Uso font di default.")

def main():
    set_chinese_font()
    plt.rcParams['axes.unicode_minus'] = False

    # 1. Configurazione percorso
    data_dirs = [
        './data/HWDB1.0part1',
        './data/HWDB1.0part2',
        './data/HWDB1.0part3',
        './data/Gnt1.1TrainPart1',
        './data/Gnt1.1TrainPart2'
    ]
    
    # 2. Caricamento file
    gnt_files = get_gnt_files(data_dirs)
    if not gnt_files:
        return

    samples = read_multiple_gnt(gnt_files)
    print(f"\nNumero totale di campioni: {len(samples)}")

    # 3. Visualizzazione esempio
    if len(samples) > 210:
        primo_campione = samples[210]
        print(f"Esempio - Tag Code: {primo_campione['tag_code']}")
        
        plt.figure(figsize=(5, 5))
        plt.title(f"Carattere: {primo_campione['tag_code']}")
        plt.imshow(primo_campione['image'], cmap='gray')
        plt.axis('off')
        plt.show()

    # 4. Analisi distribuzione
    distribution = find_distributions(samples)
    
    print("\n--- Top 20 Caratteri più comuni ---")
    for tag, freq in distribution.most_common(20):
        print(f"Carattere: {tag} | Occorrenze: {freq}")

    print(f"\nNumero di classi distinte: {len(distribution)}")

    rare_chars = [c for c, n in distribution.items() if n < 5]
    print(f"Numero di caratteri rari (meno di 5 occorrenze): {len(rare_chars)}")

    save_samples(samples)

if __name__ == "__main__":
    main()
