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