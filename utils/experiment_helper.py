import os
import re

def get_next_experiment_number(runs_dir="runs", prefix="experiment"):
    if not os.path.exists(runs_dir):
        return 1

    # niente $ finale: i nomi con suffisso (experiment118_finetune,
    # experiment118_phaseB) devono contare nel max, altrimenti il counter
    # riassegna numeri gia' usati
    pattern = re.compile(rf"^{prefix}(\d+)")
    existing_numbers = []

    for name in os.listdir(runs_dir):
        match = pattern.match(name)
        if match:
            existing_numbers.append(int(match.group(1)))

    return max(existing_numbers, default=0) + 1

def get_finetune_run_name(init_weights_from, runs_dir="runs", tag=None):
    """
    Nome per una run di fine-tuning partita da un checkpoint pretrained.

    Schema: experiment{P}_ft{K}, dove P e' il numero del parent (estratto dal
    basename del checkpoint) e K e' un contatore per-parent. Da uno stesso
    pretrained si possono quindi fare piu' fine-tuning, ognuno con il proprio
    K incrementale (experiment133_ft1, experiment133_ft2, ...).

    Se `tag` e' specificato il nome diventa experiment{P}_{tag}_ft{K}; il
    contatore K resta condiviso tra run taggate e non taggate dello stesso
    parent, cosi' i numeri non vengono riassegnati.
    """
    basename = os.path.basename(init_weights_from)

    parent_match = re.match(r"^experiment(\d+)", basename)
    if not parent_match:
        raise ValueError(
            f"Impossibile derivare il nome della run di fine-tuning da "
            f"'{init_weights_from}': il basename non inizia con 'experiment<N>'. "
            f"Passa --run-name esplicitamente."
        )

    parent_num = parent_match.group(1)

    # Contatore ft per-parent: esperimenti di altri parent (es. experiment13)
    # non collidono perche' il numero parent e' letterale nel pattern.
    # Il tag opzionale non spezza il contatore: sia experiment{P}_ft{K} sia
    # experiment{P}_{tag}_ft{K} contribuiscono allo stesso massimo.
    pattern = re.compile(rf"^experiment{parent_num}(?:_[A-Za-z0-9]+)?_ft(\d+)$")

    existing_ft = []
    if os.path.exists(runs_dir):
        for name in os.listdir(runs_dir):
            match = pattern.match(name)
            if match:
                existing_ft.append(int(match.group(1)))

    next_ft = max(existing_ft, default=0) + 1

    prefix = f"experiment{parent_num}_{tag}" if tag else f"experiment{parent_num}"
    return f"{prefix}_ft{next_ft}"