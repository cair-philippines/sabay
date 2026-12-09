"""
Prepare Data - MFCCs Analysis Expert

Extracts 13-dim MFCC + delta + delta-delta features (mean and std over time
for each of the 3 x 13 = 39 coefficients -> 78 features total) from each
learner's "Student"-labeled speech segments. Reuses the same canonical 5-fold
split as every other base learner.

Usage:
    python prepare_data.py --csv-path ../../data/silver/Overall_Learner_Data.csv \
                            --output-dir ../../data/silver/mfcc-folds
"""
import argparse
import json
import os
import sys
import traceback

import numpy as np
import pandas as pd
import librosa

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import set_seed, SEED, DISABILITIES, preprocess_audio, prepare_exploded_folds  # noqa: E402

SAMPLING_RATE = 44100
N_MFCC = 13
N_MFCC_FEATURES = N_MFCC * 3 * 2  # (mfcc, delta, delta-delta) x (mean, std) = 78

MFCC_COLS = [str(i) for i in range(N_MFCC_FEATURES)]
FEATURE_COLS = MFCC_COLS + [
    "task_1", "task_2", "task_3", "task_4", "part_1", "part_2", "part_3", "part_4", "part_5",
]


def _task_onehot(task_num: int) -> list:
    return [1 if task_num == t else 0 for t in (1, 2, 3, 4)]


def _phase_onehot(task_phase: str) -> list:
    return [1 if task_phase == p else 0 for p in ("0", "1", "2", "3", "4")]


def return_blank_mfccs(sr: int) -> list:
    """78-dim all-zero MFCC feature vector, used when a task recording is missing."""
    n_fft = int(sr * 0.020)
    hop_length = int(sr * 0.010)
    mfccs = librosa.feature.mfcc(y=np.zeros(sr * 5), sr=sr, n_mfcc=N_MFCC, n_fft=n_fft, hop_length=hop_length)
    d_mfccs = librosa.feature.delta(mfccs, width=5, order=1)
    dd_mfccs = librosa.feature.delta(mfccs, width=5, order=2)
    return _summarize(mfccs, d_mfccs, dd_mfccs)


def _summarize(mfccs, d_mfccs, dd_mfccs) -> list:
    mfccs_mean = mfccs.T.mean(axis=0).reshape(-1)
    mfccs_std = mfccs.T.std(axis=0, ddof=1).reshape(-1)
    d_mfccs_mean = d_mfccs.T.mean(axis=0).reshape(-1)
    d_mfccs_std = d_mfccs.T.std(axis=0, ddof=1).reshape(-1)
    dd_mfccs_mean = dd_mfccs.T.mean(axis=0).reshape(-1)
    dd_mfccs_std = dd_mfccs.T.std(axis=0, ddof=1).reshape(-1)
    return np.hstack((mfccs_mean, mfccs_std, d_mfccs_mean, d_mfccs_std, dd_mfccs_mean, dd_mfccs_std)).tolist()


def get_mfccs_features(audio_path, json_path, task_num, task_phase) -> list:
    task_arr = _task_onehot(task_num)
    part_arr = _phase_onehot(task_phase)

    if isinstance(audio_path, float) or isinstance(json_path, float):
        return return_blank_mfccs(SAMPLING_RATE) + task_arr + part_arr

    y, sr = librosa.load(audio_path, sr=SAMPLING_RATE)
    y, sr = preprocess_audio(y, sr=sr, is_file=False)
    duration = librosa.get_duration(path=audio_path, sr=SAMPLING_RATE)

    with open(json_path, "r") as f:
        json_file = json.load(f)

    y_final = None
    try:
        for result in json_file["result"]:
            if result["from_name"] == "label" and result["value"]["labels"][0] == "Student":
                start_time = int(np.floor(max(0, result["value"]["start"]) * SAMPLING_RATE))
                end_time = int(np.ceil(min(result["value"]["end"], duration) * SAMPLING_RATE))
                y_final = np.hstack((y_final, y[start_time:end_time])) if y_final is not None else y[start_time:end_time]

        if y_final is None:
            return return_blank_mfccs(SAMPLING_RATE) + task_arr + part_arr

        n_fft = int(sr * 0.020)
        hop_length = int(sr * 0.010)
        mfccs = librosa.feature.mfcc(y=y_final, sr=sr, n_mfcc=N_MFCC, n_fft=n_fft, hop_length=hop_length)
        d_mfccs = librosa.feature.delta(mfccs, width=5, order=1)
        dd_mfccs = librosa.feature.delta(mfccs, width=5, order=2)
        return _summarize(mfccs, d_mfccs, dd_mfccs) + task_arr + part_arr
    except Exception:
        traceback.print_exc()
        return return_blank_mfccs(SAMPLING_RATE) + task_arr + part_arr


def extract_features_for_fold(X_fold: pd.DataFrame) -> pd.DataFrame:
    X_fold = X_fold.copy()
    X_fold[FEATURE_COLS] = X_fold.apply(
        lambda x: get_mfccs_features(x["audio_path"], x["json_path"], x["task"], x["task_phase"]),
        axis=1, result_type="expand",
    )
    X_fold.columns = X_fold.columns.astype(str)
    return X_fold


def main(csv_path: str, output_dir: str, seed: int = SEED):
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    print("Building canonical exploded folds...")
    X_train_folds, X_val_folds, y_train, y_val, X_test, y_test = prepare_exploded_folds(csv_path=csv_path, seed=seed)

    print("Extracting MFCC features (train folds)...")
    X_train_folds = [extract_features_for_fold(X) for X in X_train_folds]
    print("Extracting MFCC features (val folds)...")
    X_val_folds = [extract_features_for_fold(X) for X in X_val_folds]
    print("Extracting MFCC features (test set)...")
    X_test = extract_features_for_fold(X_test)

    import pickle

    with open(os.path.join(output_dir, "train_folds.pkl"), "wb") as f:
        pickle.dump({"X": X_train_folds, "y": y_train}, f)
    with open(os.path.join(output_dir, "val_folds.pkl"), "wb") as f:
        pickle.dump({"X": X_val_folds, "y": y_val}, f)
    with open(os.path.join(output_dir, "test.pkl"), "wb") as f:
        pickle.dump({"X": X_test, "y": y_test}, f)

    print(f"Saved MFCC folds to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract MFCC features for the MFCCs Analysis Expert.")
    parser.add_argument("--csv-path", default="../../data/silver/Overall_Learner_Data.csv")
    parser.add_argument("--output-dir", default="../../data/silver/mfcc-folds")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    main(args.csv_path, args.output_dir, args.seed)
