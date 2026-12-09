"""
Prepare Data - XGBoost (MFCC baseline)

Extracts 12-dim MFCCs + delta + delta-delta features (36 dims total) for each
20ms/10-hop frame of every training/validation audio file, pads/stacks a 5-frame
context window around each frame (36 * 5 = 180 feature columns), and labels each
frame as Silence (0) / Student (1) / Teacher (2) from its Label Studio JSON.

Output: one parquet file per fold for train and val, each with columns
    feature_0 ... feature_179, label
saved under `--output-dir` (default: ../../data/silver/xgboost-folds).

Usage:
    python prepare_data.py --csv-path ../../data/silver/Overall_Learner_Data.csv \
                            --output-dir ../../data/silver/xgboost-folds
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import librosa
from librosa.feature import mfcc, delta

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import set_seed, SEED, prepare_folds, get_filepaths_per_fold, preprocess_audio  # noqa: E402


def pad_on_both_sides(arr: np.ndarray) -> np.ndarray:
    """
    Stacks a 5-frame sliding context window (2 before, current, 2 after) around
    each frame, so each output column is a flattened 36*5 = 180 length vector.
    """
    final_x_shape = arr.shape[0] * 5
    final_y_shape = arr.shape[1]
    current_arr = np.concatenate((np.zeros((arr.shape[0], 2)), arr, np.zeros((arr.shape[0], 2))), axis=1)
    padded_arr = np.empty((final_x_shape, final_y_shape), dtype=arr.dtype)
    for idx in range(0, final_y_shape):
        padded_arr[:, idx] = current_arr[:, idx : idx + 5].flatten()
    return padded_arr


def extract_features_for_file(audio_path: str, json_path: str) -> pd.DataFrame:
    """Extracts the 180-dim contextual MFCC features + frame-level label for one file."""
    y, sr = librosa.load(audio_path, sr=16000)
    y_norm, sr = preprocess_audio(y, sr=sr, is_file=False)

    n_fft = int(sr * 0.020)  # 20ms frame size
    hop_length = int(sr * 0.010)  # 10ms hop

    mfccs = mfcc(y=y_norm, sr=sr, n_mfcc=12, n_fft=n_fft, hop_length=hop_length)
    d_mfccs = delta(mfccs, width=5, order=1)
    dd_mfccs = delta(mfccs, width=5, order=2)

    with open(json_path, "r") as f:
        json_file = json.load(f)

    num_frames = mfccs.shape[1]
    y_true = np.zeros(num_frames, dtype=int)

    for result in json_file["result"]:
        if result["from_name"] != "label":
            continue
        start_frame = max(0, int(result["value"]["start"] * sr / hop_length))
        end_frame = min(num_frames, int(result["value"]["end"] * sr / hop_length))

        label_val = 0
        if "Teacher" in result["value"]["labels"]:
            label_val = 2
        elif "Student" in result["value"]["labels"]:
            label_val = 1
        y_true[start_frame:end_frame] = label_val

    concatenated_mfccs = np.concatenate((mfccs, d_mfccs, dd_mfccs))  # (36, num_frames)
    result_arr = pad_on_both_sides(concatenated_mfccs).T  # (num_frames, 180)
    feature_df = pd.DataFrame(np.hstack((result_arr, y_true.reshape(-1, 1))))
    return feature_df


def build_fold_dataframe(fold_filepaths) -> pd.DataFrame:
    """Extracts + concatenates features for every (audio, json) pair in a fold."""
    list_df = []
    for audio_path, json_path in fold_filepaths:
        try:
            list_df.append(extract_features_for_file(audio_path, json_path))
        except Exception as e:
            print(f"  [WARN] Skipping {audio_path}: {e}")
    return pd.concat(list_df, axis=0).reset_index(drop=True) if list_df else pd.DataFrame()


def main(csv_path: str, output_dir: str, seed: int = SEED):
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    print("Building stratified folds from learner metadata...")
    training_folds, val_folds, X_test, y_test = prepare_folds(csv_path=csv_path, seed=seed)
    filepaths_train, filepaths_val, filepaths_test = get_filepaths_per_fold(
        training_folds, val_folds, X_test, y_test
    )

    for n, fold in enumerate(filepaths_train, start=1):
        print(f"[Train] Extracting features for fold {n}/5 ({len(fold)} files)...")
        df_train = build_fold_dataframe(fold)
        out_path = os.path.join(output_dir, f"fold_{n}_train.parquet")
        df_train.to_parquet(out_path)
        print(f"  Saved {out_path} ({df_train.shape})")

    for n, fold in enumerate(filepaths_val, start=1):
        print(f"[Val] Extracting features for fold {n}/5 ({len(fold)} files)...")
        df_val = build_fold_dataframe(fold)
        out_path = os.path.join(output_dir, f"fold_{n}_val.parquet")
        df_val.to_parquet(out_path)
        print(f"  Saved {out_path} ({df_val.shape})")

    print(f"[Test] Extracting features for held-out test set ({len(filepaths_test[0])} files)...")
    df_test = build_fold_dataframe(filepaths_test[0])
    out_path = os.path.join(output_dir, "test.parquet")
    df_test.to_parquet(out_path)
    print(f"  Saved {out_path} ({df_test.shape})")
    print("NOTE: The test set should only be used for the final held-out evaluation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare MFCC features for the XGBoost baseline model.")
    parser.add_argument("--csv-path", default="../../data/silver/Overall_Learner_Data.csv")
    parser.add_argument("--output-dir", default="../../data/silver/xgboost-folds")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    main(args.csv_path, args.output_dir, args.seed)
