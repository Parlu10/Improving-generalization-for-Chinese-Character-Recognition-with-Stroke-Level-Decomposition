'''
Funzioni di parsing dei file .gnt (formato binario CASIA/HWDB/GNT).
Condivise tra i loader del pacchetto datasets.
'''

import os
import struct
from collections import Counter

import numpy as np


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
