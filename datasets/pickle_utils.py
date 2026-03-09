import pickle
import bz2
import os
import io
from tqdm import tqdm


import pickle
import bz2
import os
import io
from tqdm import tqdm


def save_samples(samples, filename="samples_data.pkl", compress=False, compresslevel=5):
    base_path = os.path.dirname(os.path.abspath(__file__))
    
    if compress and not filename.endswith(".bz2"):
        filename += ".bz2"

    export_path = os.path.join(base_path, '..', 'data', filename)

    print(f"Salvataggio in {export_path}...")

    open_func = bz2.open if compress else open

    with open_func(export_path, "wb") as f:
        with io.BufferedWriter(f, buffer_size=4 * 1024 * 1024) as bf:
            with tqdm.wrapattr(bf, "write", desc="Scrittura", unit="B", unit_scale=True) as fout:
                pickle.dump(samples, fout, protocol=pickle.HIGHEST_PROTOCOL)


def load_samples(filename="samples_data.pkl"):
    base_path = os.path.dirname(os.path.abspath(__file__))
    export_path = os.path.join(base_path, '..', 'data', filename)

    file_size = os.path.getsize(export_path)

    print(f"Caricamento di {export_path} ({file_size / 1e9:.2f} GB)...")

    # rileva automaticamente se è compresso
    open_func = bz2.open if filename.endswith(".bz2") else open

    with open_func(export_path, "rb") as f:
        with io.BufferedReader(f, buffer_size=4 * 1024 * 1024) as bf:
            with tqdm.wrapattr(
                bf,
                "read",
                total=file_size,
                desc="Caricamento",
                unit="B",
                unit_scale=True
            ) as fin:
                samples = pickle.load(fin)

    return samples