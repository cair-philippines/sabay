"""
Prepare Data - Articulation Analysis Expert

Extracts formant features (F1/F2 mean/std) from each learner's "Student"-labeled
speech, computes each learner's Bark-scale vowel-space convex hull (perimeter +
area) across their formant clouds, and merges in a Levenshtein-distance
"was the target word correctly pronounced" feature from a transcript CSV.

Only tasks 3 and 4 (word-repetition tasks) are used, unlike the other three
base learners which use tasks 1-4.

Usage:
    python prepare_data.py --csv-path ../../data/silver/Overall_Learner_Data.csv \
                            --transcript-csv ../../data/silver/Exploded_Overall_Learner_Data_with_Transcripts.csv \
                            --output-dir ../../data/silver/articulation-folds
"""
import argparse
import json
import os
import re
import sys
import traceback

import numpy as np
import pandas as pd
import librosa
import parselmouth
from scipy.spatial import ConvexHull

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import set_seed, SEED, DISABILITIES, preprocess_audio, prepare_exploded_folds  # noqa: E402

SAMPLING_RATE = 44100
NOT_SPOKEN_SENTINEL = 2  # matches the notebook's final lev_dist sentinel for "no transcript / not spoken"

FEATURE_COLS = [
    "f1_mean", "f1_std", "f2_mean", "f2_std", "perim_chull_bark", "area_chull_bark", "lev_dist",
    "task_1", "task_2", "task_3", "task_4", "part_1", "part_2", "part_3", "part_4", "part_5",
]

REFERENCE_WORDS = {
    "3-0": "bukirin", "3-1": "kaibigan", "3-2": "boses", "3-3": "maganda", "3-4": "lupa",
    "4-0": "aho", "4-1": "esa", "4-2": "ige", "4-3": "ori", "4-4": "ulu",
}


def return_ref_word(task_id: str) -> str:
    return REFERENCE_WORDS.get(task_id, "")


def lev_processor(s: str) -> str:
    s = s.casefold().strip()
    return re.sub(r"[^\w\s]", "", s)


def compute_lev_dist(transcript, task_id) -> float:
    """Levenshtein distance between a transcript and the task's reference word (-1 if not spoken)."""
    if not isinstance(transcript, str) or not transcript.strip():
        return -1
    from rapidfuzz.distance import Levenshtein

    ref_word = return_ref_word(task_id)
    if not ref_word:
        return -1
    return float(Levenshtein.distance(lev_processor(transcript), lev_processor(ref_word)))


def _task_onehot(task_num: int) -> list:
    return [1 if task_num == t else 0 for t in (1, 2, 3, 4)]


def _phase_onehot(task_phase: str) -> list:
    return [1 if task_phase == p else 0 for p in ("0", "1", "2", "3", "4")]


def get_formant_features(audio_path, json_path, task_num, task_phase):
    """Returns [f1_mean, f2_mean, f1_std, f2_std] + task/phase one-hots for one file."""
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

        f1_mean, f2_mean, f1_std, f2_std = _extract_f1_f2(y_final)
        return [f1_mean, f2_mean, f1_std, f2_std] + task_arr + part_arr
    except Exception:
        traceback.print_exc()
        return [-1, -1, -1, -1] + task_arr + part_arr


def _formant_track(y_final):
    sound = parselmouth.Sound(y_final, sampling_frequency=SAMPLING_RATE)
    formant = sound.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=5500, window_length=0.025)
    f1_list, f2_list = [], []
    num_frames = formant.get_number_of_frames()
    for i in range(1, num_frames + 1):
        f1 = formant.get_value_at_time(1, formant.get_time_from_frame_number(i))
        f2 = formant.get_value_at_time(2, formant.get_time_from_frame_number(i))
        if f1 and f2:
            f1_list.append(f1)
            f2_list.append(f2)
    return f1_list, f2_list


def _extract_f1_f2(y_final):
    f1_list, f2_list = _formant_track(y_final)
    f1_mean = np.nanmean(f1_list)
    f1_std = np.nanstd(f1_list)
    f2_mean = np.nanmean(f2_list)
    f2_std = np.nanstd(f2_list)
    return f1_mean, f2_mean, f1_std, f2_std


def _hz2bark(f):
    z = 26.81 / (1 + 1960 / f) - 0.53
    if z < 2:
        z += 0.15 * (2 - z)
    elif z > 20.1:
        z += 0.22 * (z - 20.1)
    return z


def get_both_bark_formant_1_and_2(audio_path, json_path):
    """Returns (f1_mean_bark, f2_mean_bark) for one file, or np.nan on failure -- used to build the convex hull."""
    if isinstance(audio_path, float) or isinstance(json_path, float):
        return np.nan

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

        f1_list, f2_list = _formant_track(y_final)
        f1_mean = _hz2bark(np.nanmean(f1_list))
        f2_mean = _hz2bark(np.nanmean(f2_list))
        return (f1_mean, f2_mean)
    except Exception:
        traceback.print_exc()
        return np.nan


def compute_convex_hull_formants(fold: pd.DataFrame):
    """Per-learner Bark-scale vowel-space convex hull perimeter + area, from each file's (F1, F2) point."""
    grouped = fold.dropna(subset=["f1_and_f2_means"]).groupby("lrn_idx")["f1_and_f2_means"].agg(list)
    perim = grouped.apply(lambda x: ConvexHull(np.array(x)).area if len(x) >= 3 else np.nan)
    area = grouped.apply(lambda x: ConvexHull(np.array(x)).volume if len(x) >= 3 else np.nan)
    return perim, area


def merge_chull_with_fold(fold: pd.DataFrame, perim: pd.Series, area: pd.Series) -> pd.DataFrame:
    perim = perim.reset_index()
    area = area.reset_index()
    perim.columns = ["lrn_idx", "perim_chull_bark"]
    area.columns = ["lrn_idx", "area_chull_bark"]
    fold = fold.merge(perim, on="lrn_idx", how="left").merge(area, on="lrn_idx", how="left")
    return fold


def restrict_to_articulation_tasks(X_fold: pd.DataFrame) -> pd.DataFrame:
    return X_fold[X_fold["task"].isin([3, 4])].copy()


def extract_features_for_fold(X_fold: pd.DataFrame, transcript_df: pd.DataFrame = None) -> pd.DataFrame:
    X_fold = restrict_to_articulation_tasks(X_fold)

    cols = ["f1_mean", "f2_mean", "f1_std", "f2_std", "task_1", "task_2", "task_3", "task_4",
            "part_1", "part_2", "part_3", "part_4", "part_5"]
    X_fold[cols] = X_fold.apply(
        lambda x: get_formant_features(x["audio_path"], x["json_path"], x["task"], x["task_phase"]),
        axis=1, result_type="expand",
    )

    X_fold["f1_and_f2_means"] = X_fold.apply(
        lambda x: get_both_bark_formant_1_and_2(x["audio_path"], x["json_path"]), axis=1
    )
    perim, area = compute_convex_hull_formants(X_fold)
    X_fold = merge_chull_with_fold(X_fold, perim, area)
    X_fold["perim_chull_bark"] = X_fold["perim_chull_bark"].fillna(-1)
    X_fold["area_chull_bark"] = X_fold["area_chull_bark"].fillna(-1)

    if transcript_df is not None:
        X_fold = X_fold.merge(transcript_df[["lrn_idx", "task_id", "lev_dist"]], on=["lrn_idx", "task_id"], how="left")
    else:
        X_fold["lev_dist"] = np.nan
    X_fold["lev_dist"] = X_fold["lev_dist"].fillna(-1).apply(lambda x: NOT_SPOKEN_SENTINEL if x == -1 else x)

    return X_fold


def main(csv_path: str, transcript_csv: str, output_dir: str, seed: int = SEED):
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    transcript_df = None
    if transcript_csv and os.path.exists(transcript_csv):
        transcript_df = pd.read_csv(transcript_csv)
        if "lev_dist" not in transcript_df.columns and "transcript" in transcript_df.columns:
            transcript_df["lev_dist"] = transcript_df.apply(
                lambda x: compute_lev_dist(x["transcript"], x["task_id"]), axis=1
            )
        print(f"Loaded transcript/lev_dist reference from {transcript_csv}")
    else:
        print("No transcript CSV found -- lev_dist will default to the 'not spoken' sentinel for all rows.")

    print("Building canonical exploded folds...")
    X_train_folds, X_val_folds, y_train, y_val, X_test, y_test = prepare_exploded_folds(csv_path=csv_path, seed=seed)

    print("Extracting articulation features (train folds)...")
    X_train_folds = [extract_features_for_fold(X, transcript_df) for X in X_train_folds]
    print("Extracting articulation features (val folds)...")
    X_val_folds = [extract_features_for_fold(X, transcript_df) for X in X_val_folds]
    print("Extracting articulation features (test set)...")
    X_test = extract_features_for_fold(X_test, transcript_df)

    # y must be re-aligned since rows outside tasks {3,4} were dropped
    y_train = {d: [y_train[d][n].loc[X_train_folds[n].index] for n in range(len(X_train_folds))] for d in DISABILITIES}
    y_val = {d: [y_val[d][n].loc[X_val_folds[n].index] for n in range(len(X_val_folds))] for d in DISABILITIES}
    y_test = {d: y_test[d].loc[X_test.index] for d in DISABILITIES}

    import pickle

    with open(os.path.join(output_dir, "train_folds.pkl"), "wb") as f:
        pickle.dump({"X": X_train_folds, "y": y_train}, f)
    with open(os.path.join(output_dir, "val_folds.pkl"), "wb") as f:
        pickle.dump({"X": X_val_folds, "y": y_val}, f)
    with open(os.path.join(output_dir, "test.pkl"), "wb") as f:
        pickle.dump({"X": X_test, "y": y_test}, f)

    print(f"Saved articulation folds to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract articulation features for the Articulation Analysis Expert.")
    parser.add_argument("--csv-path", default="../../data/silver/Overall_Learner_Data.csv")
    parser.add_argument(
        "--transcript-csv", default="../../data/silver/Exploded_Overall_Learner_Data_with_Transcripts.csv",
        help="CSV with lrn_idx/task_id/lev_dist (or lrn_idx/task_id/transcript) columns. Optional."
    )
    parser.add_argument("--output-dir", default="../../data/silver/articulation-folds")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    main(args.csv_path, args.transcript_csv, args.output_dir, args.seed)
