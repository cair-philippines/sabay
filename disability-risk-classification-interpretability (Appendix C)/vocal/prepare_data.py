"""
Prepare Data - Vocal Analysis Expert

Extracts vocal-quality features (local jitter, local shimmer, harmonics-to-noise
ratio mean/std) from each learner's task recordings, using only the "Student"-
labeled speech segments. Builds the canonical 5-fold split (shared with every
other base learner) once, and reuses it for both learning_disability and
speech_language_disorder training (disorder only changes the `y` used
downstream in train.py -- the extracted features are identical).

Usage:
    python prepare_data.py --csv-path ../../data/silver/Overall_Learner_Data.csv \
                            --output-dir ../../data/silver/vocal-folds
"""
import argparse
import json
import os
import sys
import traceback

import numpy as np
import pandas as pd
import librosa
import parselmouth
from parselmouth.praat import call

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import set_seed, SEED, DISABILITIES, preprocess_audio, prepare_exploded_folds  # noqa: E402

SAMPLING_RATE = 44100

FEATURE_COLS = [
    "local_jitter", "local_shimmer", "hnr_mean", "hnr_std",
    "task_1", "task_2", "task_3", "task_4",
    "part_1", "part_2", "part_3", "part_4", "part_5",
]


def _task_onehot(task_num: int) -> list:
    return [1 if task_num == t else 0 for t in (1, 2, 3, 4)]


def _phase_onehot(task_phase: str) -> list:
    return [1 if task_phase == p else 0 for p in ("0", "1", "2", "3", "4")]


def get_vocal_features(audio_path, json_path, task_num, task_phase) -> list:
    """Extracts (local_jitter, local_shimmer, hnr_mean, hnr_std) + task/phase one-hots for one file."""
    task_arr = _task_onehot(task_num)
    part_arr = _phase_onehot(task_phase)

    if isinstance(audio_path, float) or isinstance(json_path, float):
        return [-1, -1, -1, -1] + task_arr + part_arr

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

        sound = parselmouth.Sound(y_final, sampling_frequency=SAMPLING_RATE)
        pitch_floor, pitch_ceiling = 75, 600
        point_process = call(sound, "To PointProcess (periodic, cc)", pitch_floor, pitch_ceiling)

        local_jitter = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        local_shimmer = call([sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)

        harmonicity = call(sound, "To Harmonicity (cc)", 0.01, 100, 0.1, 1.0)
        hnr_mean = call(harmonicity, "Get mean", 0, 0)
        hnr_std = call(harmonicity, "Get standard deviation", 0, 0)

        return [local_jitter, local_shimmer, hnr_mean, hnr_std] + task_arr + part_arr
    except Exception:
        traceback.print_exc()
        return [-1, -1, -1, -1] + task_arr + part_arr


def extract_features_for_fold(X_fold: pd.DataFrame) -> pd.DataFrame:
    X_fold = X_fold.copy()
    X_fold[FEATURE_COLS] = X_fold.apply(
        lambda x: get_vocal_features(x["audio_path"], x["json_path"], x["task"], x["task_phase"]),
        axis=1, result_type="expand",
    )
    return X_fold


def main(csv_path: str, output_dir: str, seed: int = SEED):
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    print("Building canonical exploded folds...")
    X_train_folds, X_val_folds, y_train, y_val, X_test, y_test = prepare_exploded_folds(csv_path=csv_path, seed=seed)

    print("Extracting vocal features (train folds)...")
    X_train_folds = [extract_features_for_fold(X) for X in X_train_folds]
    print("Extracting vocal features (val folds)...")
    X_val_folds = [extract_features_for_fold(X) for X in X_val_folds]
    print("Extracting vocal features (test set)...")
    X_test = extract_features_for_fold(X_test)

    import pickle

    with open(os.path.join(output_dir, "train_folds.pkl"), "wb") as f:
        pickle.dump({"X": X_train_folds, "y": y_train}, f)
    with open(os.path.join(output_dir, "val_folds.pkl"), "wb") as f:
        pickle.dump({"X": X_val_folds, "y": y_val}, f)
    with open(os.path.join(output_dir, "test.pkl"), "wb") as f:
        pickle.dump({"X": X_test, "y": y_test}, f)

    print(f"Saved vocal folds to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract vocal features for the Vocal Analysis Expert.")
    parser.add_argument("--csv-path", default="../../data/silver/Overall_Learner_Data.csv")
    parser.add_argument("--output-dir", default="../../data/silver/vocal-folds")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    main(args.csv_path, args.output_dir, args.seed)
