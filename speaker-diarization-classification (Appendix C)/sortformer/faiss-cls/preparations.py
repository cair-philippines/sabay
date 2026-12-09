"""
Prepare Data - Sortformer + FAISS speaker classification

Builds the canonical 5-fold split, writes NeMo diarization manifests + RTTMs
per fold, and builds the per-fold FAISS embedding bank (labeled
student/teacher speaker embeddings) that `train.py` / `eval.py` / `infer.py`
rely on.

Usage:
    python preparations.py
"""
import argparse
import glob
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from common.utils import DEFAULT_EMBEDDING_MODEL_NAME, SAMPLING_RATE, SEED, embed_segment, get_embedding_model, set_seed

LABEL2ID = {"teacher": 0, "student": 1}
LEARNER_DATA_CSV = "../../data/silver/Overall_Learner_Data.csv"
NEMO_CONFIGS_DIR = "../../data/sensitive/nemo-configs"
FAISS_EMBEDDINGS_DIR = "../../data/sensitive/faiss-embeddings"
N_FOLDS = 5


# ---------------------------------------------------------------------------
# Fold splitting
# ---------------------------------------------------------------------------
def prepare_folds(csv_path: str = LEARNER_DATA_CSV, seed: int = SEED, n_folds: int = N_FOLDS):
    """
    Builds the canonical 80/20 train-val/test split (stratified by
    disability label), then a Stratified K-Fold split of the train-val
    portion.

    Args:
        csv_path: Path to the overall learner metadata CSV.
        seed: Random seed for both splits.
        n_folds: Number of stratified folds.

    Returns:
        training_folds, val_folds: lists of (X, y) tuples, one per fold.
        X_test, y_test: held-out test set (features, labels).
    """
    df_classes = pd.read_csv(csv_path)
    df_classes.dropna(inplace=True)
    df_classes["Learning Disability"] = df_classes["disabilities"].apply(lambda x: "Learning Disability" in x)
    df_classes["Speech/Language Disorder"] = df_classes["disabilities"].apply(
        lambda x: "Speech/Language Disorder" in x
    )

    X = df_classes.iloc[:, 1:12]
    y = df_classes.apply(
        lambda x: 1
        if x["Learning Disability"] and x["Speech/Language Disorder"]
        else 1
        if x["Learning Disability"]
        else 2
        if x["Speech/Language Disorder"]
        else 0,
        axis=1,
    )

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    training_folds, val_folds = [], []
    for train_index, val_index in skf.split(X_trainval, y_trainval):
        training_folds.append((X_trainval.iloc[train_index], y_trainval.iloc[train_index]))
        val_folds.append((X_trainval.iloc[val_index], y_trainval.iloc[val_index]))

    return training_folds, val_folds, X_test, y_test


def _resolve_filepaths(X_fold: pd.DataFrame) -> list:
    """Resolves a fold's `new_path` directories into concrete (audio_path, json_path) pairs."""
    fold_json_audio_list = []
    for folder_path in X_fold["new_path"]:
        audio_paths = sorted(glob.glob(folder_path + "/*.wav"))
        json_paths = sorted(glob.glob(folder_path + "/*.json"))
        fold_json_audio_list.extend(zip(audio_paths, json_paths))
    return fold_json_audio_list


def get_filepaths_per_fold(training_folds: list, val_folds: list, X_test: pd.DataFrame, y_test: pd.Series):
    """
    Resolves each fold's dataframe rows (`new_path` directories) into
    concrete (audio_path, json_path) pairs on disk.

    Returns:
        filepaths_per_training_fold, filepaths_per_val_fold: lists of
            (audio_path, json_path) lists, one per fold.
        filepaths_per_test_fold: single-element list containing the test
            set's (audio_path, json_path) list.
    """
    filepaths_per_training_fold = [_resolve_filepaths(fold[0]) for fold in training_folds]
    filepaths_per_val_fold = [_resolve_filepaths(fold[0]) for fold in val_folds]
    filepaths_per_test_fold = [_resolve_filepaths(X_test)]
    return filepaths_per_training_fold, filepaths_per_val_fold, filepaths_per_test_fold


# ---------------------------------------------------------------------------
# NeMo diarization manifests + RTTMs
# ---------------------------------------------------------------------------
def _write_manifest_for_fold(fold_filepaths: list, manifest_path: str) -> None:
    """Writes one fold's RTTM files + NeMo diarization manifest."""
    manifest = []
    for audio_path, json_path in fold_filepaths:
        from pydub import AudioSegment

        rttm_list = []
        num_speakers = set()
        duration = AudioSegment.from_file(audio_path).duration_seconds
        uri = Path(audio_path).stem

        with open(json_path, "r") as f:
            json_file = json.load(f)
        for result in json_file["result"]:
            if result["from_name"] != "label":
                continue
            start_time = max(0.0, round(result["value"]["start"], 4))
            end_time = min(duration, round(result["value"]["end"], 4))
            entry_duration = end_time - start_time
            label = str(result["value"]["labels"][0]).casefold()
            num_speakers.add(label)
            rttm_list.append(f"SPEAKER {uri} 1 {start_time} {entry_duration} <NA> <NA> {label} <NA> <NA>")

        rttm_path = str(Path(audio_path).with_suffix(".rttm"))
        with open(rttm_path, "w") as f:
            f.write("\n".join(rttm_list))

        manifest.append(
            {
                "audio_filepath": audio_path,
                "offset": 0.0,
                "duration": duration,
                "text": "-",
                "num_speakers": len(num_speakers),
                "rttm_filepath": rttm_path,
            }
        )

    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w") as f:
        for entry in manifest:
            f.write(json.dumps(entry) + "\n")


def prepare_manifest_files(filepaths_per_training_fold: list, filepaths_per_val_fold: list,
                            filepaths_per_test_fold: list, nemo_configs_dir: str = NEMO_CONFIGS_DIR) -> None:
    """
    Writes RTTM files + NeMo diarization manifests for every training/val
    fold and the held-out test set.
    """
    for n, fold in enumerate(filepaths_per_training_fold, start=1):
        _write_manifest_for_fold(fold, os.path.join(nemo_configs_dir, f"fold_{n}", "training_manifest.json"))

    for n, fold in enumerate(filepaths_per_val_fold, start=1):
        _write_manifest_for_fold(fold, os.path.join(nemo_configs_dir, f"fold_{n}", "val_manifest.json"))

    for fold in filepaths_per_test_fold:
        _write_manifest_for_fold(fold, os.path.join(nemo_configs_dir, "test_manifest.json"))


# ---------------------------------------------------------------------------
# FAISS embedding bank preparation
#
# Instead of fine-tuning a Wav2Vec2 classifier on top of Sortformer's
# diarized segments, the FAISS pipeline classifies each predicted segment by
# nearest-neighbor vote against a bank of labeled (student/teacher) speaker
# embeddings. This section builds that bank, per fold, from the ground-truth
# RTTM segments already written by `prepare_manifest_files`.
# ---------------------------------------------------------------------------
def build_embedding_bank(manifest_path: str, embedding_model, device: str = "cuda"):
    """
    Reads a manifest file (training or val), embeds every ground-truth
    student/teacher segment referenced by each entry's RTTM file.

    Returns:
        (embeddings: np.ndarray [N, D], labels: np.ndarray [N])
    """
    import librosa

    embeddings, labels = [], []

    with open(manifest_path, "r") as f:
        entries = [json.loads(line) for line in f.readlines()]

    for entry in entries:
        audio_path = entry["audio_filepath"]
        y, sr = librosa.load(audio_path, sr=SAMPLING_RATE, mono=True)

        with open(entry["rttm_filepath"], "r") as f_rttm:
            for rttm_line in f_rttm.readlines():
                if not rttm_line.strip():
                    continue
                rttm_entry = rttm_line.split(" ")
                start_time = float(rttm_entry[3])
                end_time = start_time + float(rttm_entry[4])
                label = rttm_entry[7]
                if label not in LABEL2ID:
                    continue

                start_sample = int(np.floor(start_time * sr))
                end_sample = int(np.ceil(end_time * sr))
                y_segment = y[start_sample:end_sample]
                if len(y_segment) == 0:
                    continue

                embeddings.append(embed_segment(y_segment, embedding_model, sr=sr, device=device))
                labels.append(LABEL2ID[label])

    return np.array(embeddings, dtype=np.float32), np.array(labels, dtype=np.int64)


def prepare_embedding_banks(n_folds: int = N_FOLDS, device: str = "cuda",
                            nemo_configs_dir: str = NEMO_CONFIGS_DIR,
                            output_dir: str = FAISS_EMBEDDINGS_DIR) -> None:
    """Builds and saves a per-fold (embeddings, labels) bank for both the training and validation manifests."""
    embedding_model = get_embedding_model(DEFAULT_EMBEDDING_MODEL_NAME, device=device)
    os.makedirs(output_dir, exist_ok=True)

    for n in range(1, n_folds + 1):
        print(f"--- Building FAISS embedding bank for fold {n} ---")
        train_bank = build_embedding_bank(
            os.path.join(nemo_configs_dir, f"fold_{n}", "training_manifest.json"), embedding_model, device=device
        )
        val_bank = build_embedding_bank(
            os.path.join(nemo_configs_dir, f"fold_{n}", "val_manifest.json"), embedding_model, device=device
        )

        with open(os.path.join(output_dir, f"fold_{n}_training_bank.pkl"), "wb") as f:
            pickle.dump(train_bank, f)
        with open(os.path.join(output_dir, f"fold_{n}_val_bank.pkl"), "wb") as f:
            pickle.dump(val_bank, f)

        print(f"  train embeddings: {train_bank[0].shape}, val embeddings: {val_bank[0].shape}")


def main():
    """Builds the canonical folds, NeMo manifests, and per-fold FAISS embedding banks."""
    parser = argparse.ArgumentParser(
        description="Prepare folds, NeMo manifests, and FAISS embedding banks for the Sortformer + FAISS pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python preparations.py --device cuda
        """,
    )
    parser.add_argument("--device", default="cuda", help="Device for the embedding model (default: cuda)")
    parser.add_argument("--csv-path", default=LEARNER_DATA_CSV)
    parser.add_argument("--nemo-configs-dir", default=NEMO_CONFIGS_DIR)
    parser.add_argument("--faiss-embeddings-dir", default=FAISS_EMBEDDINGS_DIR)
    args = parser.parse_args()

    set_seed()

    print("--- Preparing folds + NeMo manifests ---")
    training_folds, val_folds, X_test, y_test = prepare_folds(csv_path=args.csv_path)
    filepaths_per_training_fold, filepaths_per_val_fold, filepaths_per_test_fold = get_filepaths_per_fold(
        training_folds, val_folds, X_test, y_test
    )
    prepare_manifest_files(
        filepaths_per_training_fold, filepaths_per_val_fold, filepaths_per_test_fold,
        nemo_configs_dir=args.nemo_configs_dir,
    )

    print("--- Building FAISS embedding banks ---")
    prepare_embedding_banks(
        device=args.device, nemo_configs_dir=args.nemo_configs_dir, output_dir=args.faiss_embeddings_dir
    )
    print("--- Finished ---")


if __name__ == "__main__":
    main()
