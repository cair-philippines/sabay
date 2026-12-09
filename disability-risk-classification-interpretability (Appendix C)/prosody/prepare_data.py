"""
Prepare Data - Prosody Analysis Expert

Extracts prosodic features (pause count, lag time, pitch excursion/range, F0
mean/median, amplitude/intensity/loudness stats, speaking duration/rate,
speech-to-silence ratio) from each learner's "Student"-labeled speech segments.
Reuses the same canonical 5-fold split as every other base learner.

Usage:
    python prepare_data.py --csv-path ../../data/silver/Overall_Learner_Data.csv \
                            --output-dir ../../data/silver/prosody-folds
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
from numpy import interp

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import set_seed, SEED, DISABILITIES, preprocess_audio, prepare_exploded_folds  # noqa: E402

SAMPLING_RATE = 44100

FEATURE_COLS = [
    "pauses", "lag_time", "total_excursion", "range_hz", "f0_mean", "f0_median",
    "amp_std", "intensity_std", "loudness", "total_duration", "true_spk_duration",
    "spk_rate", "total_speech_to_silence_ratio",
    "task_1", "task_2", "task_3", "task_4", "part_1", "part_2", "part_3", "part_4", "part_5",
]
_BLANK_ROW = [-1, -1, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0]


def _task_onehot(task_num: int) -> list:
    return [1 if task_num == t else 0 for t in (1, 2, 3, 4)]


def _phase_onehot(task_phase: str) -> list:
    return [1 if task_phase == p else 0 for p in ("0", "1", "2", "3", "4")]


def calculate_total_excursion_and_range_hz(y_processed, sr):
    try:
        snd = parselmouth.Sound(y_processed, sampling_frequency=SAMPLING_RATE)
        pitch = snd.to_pitch()
        pitch_values = pitch.selected_array["frequency"]
        times = pitch.xs()

        voiced_mask = pitch_values > 0
        voiced_times = times[voiced_mask]
        voiced_f0 = pitch_values[voiced_mask]

        n_points = 20
        norm_times = np.linspace(0, 1, n_points)
        orig_norm = (voiced_times - voiced_times[0]) / (voiced_times[-1] - voiced_times[0])
        contour_vector = interp(norm_times, orig_norm, voiced_f0)

        total_excursion = contour_vector[-1] - contour_vector[0]
        range_hz = contour_vector.max() - contour_vector.min()
        return total_excursion, range_hz
    except Exception as e:
        print(e)
        return 0, -1


def identify_f0_mean_and_median(y_processed, sr):
    try:
        snd = parselmouth.Sound(y_processed, sampling_frequency=SAMPLING_RATE)
        pitch = call(snd, "To Pitch", 0.0, 75, 300)
        f0_values = pitch.selected_array["frequency"]
        f0_mean = np.nanmean(f0_values[f0_values != 0])
        f0_median = np.nanmedian(f0_values[f0_values != 0])
        return f0_mean, f0_median
    except Exception as e:
        print(e)
        return 0, 0


def return_amp_stats(y_raw, sr):
    import pyloudnorm as pyln

    try:
        amp_std = np.nanmean(y_raw)
        sound = parselmouth.Sound(y_raw, sampling_frequency=SAMPLING_RATE)
        intensity = sound.to_intensity(minimum_pitch=75, time_step=0.01)
        n_frames = call(intensity, "Get number of frames")
        int_values = np.array([call(intensity, "Get value in frame", i + 1) for i in range(n_frames)])
        intensity_std = np.nanstd(int_values)

        meter = pyln.Meter(sr)
        loudness = meter.integrated_loudness(y_raw)
        return amp_std, intensity_std, loudness
    except Exception as e:
        print(e)
        return 0, 0, 0


def get_prosody_features(audio_path, json_path, task_num, task_phase) -> list:
    task_arr = _task_onehot(task_num)
    part_arr = _phase_onehot(task_phase)

    if isinstance(audio_path, float) or isinstance(json_path, float):
        return _BLANK_ROW + task_arr + part_arr

    y_raw, sr = librosa.load(audio_path, sr=SAMPLING_RATE)
    y_processed, sr = preprocess_audio(y_raw, sr=sr, is_file=False)
    duration = librosa.get_duration(path=audio_path, sr=SAMPLING_RATE)

    with open(json_path, "r") as f:
        json_file = json.load(f)

    y_final_raw = None
    y_final_processed = None
    start_times, end_times = [], []
    pauses = 0
    student_counter = 0
    prev_end = None
    lag_time = -1

    try:
        for result in json_file["result"]:
            if result["from_name"] == "label" and result["value"]["labels"][0] == "Student":
                start_time = int(np.floor(max(0, result["value"]["start"]) * SAMPLING_RATE))
                if student_counter == 0:
                    lag_time = start_time / SAMPLING_RATE
                if prev_end is not None and prev_end != start_time:
                    pauses += 1

                end_time = int(np.ceil(min(result["value"]["end"], duration) * SAMPLING_RATE))
                start_times.append(start_time)
                end_times.append(end_time)
                if y_final_raw is not None and y_final_processed is not None:
                    y_final_raw = np.hstack((y_final_raw, y_raw[start_time:end_time]))
                    y_final_processed = np.hstack((y_final_processed, y_processed[start_time:end_time]))
                else:
                    y_final_raw = y_raw[start_time:end_time]
                    y_final_processed = y_processed[start_time:end_time]
                prev_end = end_time
                student_counter += 1

        if student_counter == 0:
            return _BLANK_ROW + task_arr + part_arr

        end_time = np.max(end_times).item() / SAMPLING_RATE
        start_time = np.min(start_times).item() / SAMPLING_RATE
        total_speaking_duration = end_time - start_time
        true_speaking_duration = len(y_final_processed) / SAMPLING_RATE
        speaking_rate = true_speaking_duration / (total_speaking_duration + 1e-8)

        total_silence = duration - true_speaking_duration
        total_speech_to_silence_ratio = true_speaking_duration / (total_silence + 1e-8)

        total_excursion, range_hz = calculate_total_excursion_and_range_hz(y_final_processed, sr)
        f0_mean, f0_median = identify_f0_mean_and_median(y_final_processed, sr)
        amp_std, intensity_std, loudness = return_amp_stats(y_final_raw, sr)

        return [
            pauses, lag_time, total_excursion, range_hz, f0_mean, f0_median,
            amp_std, intensity_std, loudness, duration, true_speaking_duration,
            speaking_rate, total_speech_to_silence_ratio,
        ] + task_arr + part_arr
    except Exception:
        traceback.print_exc()
        return _BLANK_ROW + task_arr + part_arr


def extract_features_for_fold(X_fold: pd.DataFrame) -> pd.DataFrame:
    X_fold = X_fold.copy()
    X_fold[FEATURE_COLS] = X_fold.apply(
        lambda x: get_prosody_features(x["audio_path"], x["json_path"], x["task"], x["task_phase"]),
        axis=1, result_type="expand",
    )
    return X_fold


def main(csv_path: str, output_dir: str, seed: int = SEED):
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    print("Building canonical exploded folds...")
    X_train_folds, X_val_folds, y_train, y_val, X_test, y_test = prepare_exploded_folds(csv_path=csv_path, seed=seed)

    print("Extracting prosody features (train folds)...")
    X_train_folds = [extract_features_for_fold(X) for X in X_train_folds]
    print("Extracting prosody features (val folds)...")
    X_val_folds = [extract_features_for_fold(X) for X in X_val_folds]
    print("Extracting prosody features (test set)...")
    X_test = extract_features_for_fold(X_test)

    import pickle

    with open(os.path.join(output_dir, "train_folds.pkl"), "wb") as f:
        pickle.dump({"X": X_train_folds, "y": y_train}, f)
    with open(os.path.join(output_dir, "val_folds.pkl"), "wb") as f:
        pickle.dump({"X": X_val_folds, "y": y_val}, f)
    with open(os.path.join(output_dir, "test.pkl"), "wb") as f:
        pickle.dump({"X": X_test, "y": y_test}, f)

    print(f"Saved prosody folds to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract prosody features for the Prosody Analysis Expert.")
    parser.add_argument("--csv-path", default="../../data/silver/Overall_Learner_Data.csv")
    parser.add_argument("--output-dir", default="../../data/silver/prosody-folds")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    main(args.csv_path, args.output_dir, args.seed)
