"""
Prepare Data - PyAnnote Segmentation

Builds a `pyannote.database` protocol ("MyDatabase.SpeakerDiarization.Fold_N")
from the canonical 5-fold split: for each fold, writes .lst / .rttm / .uem
files for the "train" and "development" (val) partitions, and a single YAML
database config that ties them all together with `pyannote.database.registry`.

Usage:
    python prepare_data.py --csv-path ../../data/silver/Overall_Learner_Data.csv \
                            --protocol-dir ../../data/sensitive/protocol_database \
                            --yaml-path ../../data/sensitive/protocol_database.yml
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import set_seed, SEED, prepare_folds, get_filepaths_per_fold  # noqa: E402

N_FOLDS = 5


def build_base_yaml_dict(n_folds: int = N_FOLDS) -> dict:
    """Creates the skeleton YAML structure with empty train/development slots per fold."""
    fold_protocols = {}
    for n in range(1, n_folds + 1):
        fold_protocols[f"Fold_{n}"] = {
            "scope": "global",
            "classes": ["student", "teacher"],
            "train": {"uri": None, "annotation": None, "annotated": None},
            "development": {"uri": None, "annotation": None, "annotated": None},
        }
    return {
        "Databases": {"MyDatabase": []},
        "Protocols": {"MyDatabase": {"SpeakerDiarization": fold_protocols}},
    }


def prepare_protocol(filepaths_per_fold, yaml_dict: dict, protocol_dir: str, stage: str) -> dict:
    """
    Writes .lst / .rttm / .uem for each fold's given `stage` ("train" or "development")
    and registers their paths in `yaml_dict`.
    """
    for n, fold in enumerate(filepaths_per_fold, start=1):
        folder_path = os.path.join(protocol_dir, stage, f"fold_{n}")
        os.makedirs(folder_path, exist_ok=True)

        lst_list, rttm_list, uem_list = [], [], []
        for audio_filepath, json_filepath in fold:
            uri = Path(audio_filepath).stem
            lst_list.append(uri)

            db_filepath = str(Path(audio_filepath).parents[0]) + "/{uri}.wav"
            if db_filepath not in yaml_dict["Databases"]["MyDatabase"]:
                yaml_dict["Databases"]["MyDatabase"].append(db_filepath)

            with open(json_filepath, "r") as f:
                json_file = json.load(f)

            for result in json_file["result"]:
                if result["from_name"] != "label":
                    continue
                start_time = np.round(result["value"]["start"], 4).item()
                end_time = np.round(result["value"]["end"], 4).item()
                duration = np.round(end_time - start_time, 4).item()
                label = str(result["value"]["labels"][0]).casefold()
                rttm_list.append(f"SPEAKER {uri} 1 {start_time} {duration} <NA> <NA> {label} <NA> <NA>")
                uem_list.append(f"{uri} NA {start_time} {end_time}")

        with open(os.path.join(folder_path, f"{stage}.lst"), "w") as f:
            f.write("\n".join(lst_list))
        with open(os.path.join(folder_path, f"{stage}.rttm"), "w") as f:
            f.write("\n".join(rttm_list))
        with open(os.path.join(folder_path, f"{stage}.uem"), "w") as f:
            f.write("\n".join(uem_list))

        fold_entry = yaml_dict["Protocols"]["MyDatabase"]["SpeakerDiarization"][f"Fold_{n}"][stage]
        fold_entry["uri"] = os.path.join(folder_path, f"{stage}.lst")
        fold_entry["annotation"] = os.path.join(folder_path, f"{stage}.rttm")
        fold_entry["annotated"] = os.path.join(folder_path, f"{stage}.uem")

    return yaml_dict


def write_yaml(yaml_dict: dict, yaml_path: str):
    os.makedirs(os.path.dirname(yaml_path) or ".", exist_ok=True)
    with open(yaml_path, "w") as f:
        yaml.safe_dump(yaml_dict, f, sort_keys=False)
    print(f"Wrote protocol database YAML to {yaml_path}")


def main(csv_path: str, protocol_dir: str, yaml_path: str, seed: int = SEED):
    set_seed(seed)

    print("Building stratified folds from learner metadata...")
    training_folds, val_folds, X_test, y_test = prepare_folds(csv_path=csv_path, seed=seed)
    filepaths_train, filepaths_val, _ = get_filepaths_per_fold(training_folds, val_folds, X_test, y_test)

    yaml_dict = build_base_yaml_dict(n_folds=len(filepaths_train))
    yaml_dict = prepare_protocol(filepaths_train, yaml_dict, protocol_dir, stage="train")
    yaml_dict = prepare_protocol(filepaths_val, yaml_dict, protocol_dir, stage="development")

    write_yaml(yaml_dict, yaml_path)
    print(
        "Done. Load this database at train/eval time with:\n"
        "    from pyannote.database import registry\n"
        f"    registry.load_database('{yaml_path}')"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the pyannote.database protocol from the canonical folds.")
    parser.add_argument("--csv-path", default="../../data/silver/Overall_Learner_Data.csv")
    parser.add_argument("--protocol-dir", default="../../data/sensitive/protocol_database")
    parser.add_argument("--yaml-path", default="../../data/sensitive/protocol_database.yml")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    main(args.csv_path, args.protocol_dir, args.yaml_path, args.seed)
