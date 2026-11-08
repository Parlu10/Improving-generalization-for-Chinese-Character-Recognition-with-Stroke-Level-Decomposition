'''
Questo file ha come scopo quello di importare semplicemente il dataset
facendo delle analisi preliminari su di esso.
Il Database verrà salvato nel file pickle per poterlo aprire direttamente da lì.
'''

import os
import struct
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from collections import Counter
from pickle_utils import save_samples

def get_gnt_files(directories):
    """Restituisce tutti i file .gnt presenti nelle directory specificate."""
    gnt_files = []
    for directory in directories:
        if not os.path.exists(directory):
            print(f"Errore: la directory '{directory}' non esiste.")
            continue
        files = [
            os.path.join(directory, f)
            for f in os.listdir(directory)
            if f.endswith('.gnt')
        ]
        gnt_files.extend(files)
    return gnt_files

def decode_gbk(tag_code):
    """Decodifica il tag code in formato GBK."""
    return tag_code.decode('gbk')

def read_gnt(file_path):
    """Legge un singolo file .gnt e restituisce una lista di campioni."""
    samples = []
    with open(file_path, 'rb') as f:
        while True:
            header = f.read(10)
            if not header or len(header) < 10:
                break
            
            # Parsing dell'header (4 byte size, 2 byte tag, 2 byte width, 2 byte height)
            sample_size = struct.unpack('<I', header[0:4])[0]
            tag_code = decode_gbk(header[4:6])
            width, height = struct.unpack('<HH', header[6:10])

            # Lettura dei dati dell'immagine (bitmap)
            bitmap = f.read(width * height)
            image = np.frombuffer(bitmap, dtype=np.uint8).reshape((height, width))

            samples.append({
                "tag_code": tag_code,
                "width": width,
                "height": height,
                "image": image
            })
    return samples

def read_multiple_gnt(file_paths):
    """Legge multipli file .gnt e concatena i risultati."""
    all_samples = []
    for path in file_paths:
        print(f"Lettura di: {os.path.basename(path)}...")
        samples = read_gnt(path)
        all_samples.extend(samples)
    return all_samples

def find_distributions(samples):
    """Calcola la frequenza di ogni carattere (tag_code)."""
    return Counter(sample["tag_code"] for sample in samples)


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