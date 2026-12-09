"""
Inference - XGBoost (MFCC baseline)

Runs a trained XGBoost model on a single raw audio file end-to-end:
standard preprocessing -> contextual MFCC features -> frame-level student
probability -> optional median-filter smoothing -> thresholded, merged
speaker segments.

Usage:
    python inference.py --model-path ../../models/xgboost/xgboost_val_prauc=0.70.json \
                         --audio-path /path/to/recording.wav \
                         --threshold 0.5 --kernel-size 21
"""
import argparse
import os
import sys

import numpy as np
import librosa
from librosa.feature import mfcc, delta
from scipy.signal import medfilt
from xgboost import XGBClassifier

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import preprocess_audio  # noqa: E402
from prepare_data import pad_on_both_sides  # noqa: E402

FRAME_HOP_S = 0.010  # 10ms hop -> matches training feature extraction


def load_model(model_path: str) -> XGBClassifier:
    model = XGBClassifier()
    model.load_model(model_path)
    return model


def extract_features(audio_path: str):
    y, sr = librosa.load(audio_path, sr=16000)
    y_norm, sr = preprocess_audio(y, sr=sr, is_file=False)

    n_fft = int(sr * 0.020)
    hop_length = int(sr * 0.010)

    mfccs = mfcc(y=y_norm, sr=sr, n_mfcc=12, n_fft=n_fft, hop_length=hop_length)
    d_mfccs = delta(mfccs, width=5, order=1)
    dd_mfccs = delta(mfccs, width=5, order=2)

    concatenated_mfccs = np.concatenate((mfccs, d_mfccs, dd_mfccs))
    features = pad_on_both_sides(concatenated_mfccs).T  # (num_frames, 180)
    return features, hop_length, sr


def frames_to_segments(labels: np.ndarray, hop_length: int, sr: int):
    """Collapses a per-frame label array into contiguous (start_s, end_s, label) segments."""
    segments = []
    if len(labels) == 0:
        return segments

    current_label = labels[0]
    start_frame = 0
    for i in range(1, len(labels)):
        if labels[i] != current_label:
            segments.append(
                (start_frame * hop_length / sr, i * hop_length / sr, int(current_label))
            )
            start_frame = i
            current_label = labels[i]
    segments.append((start_frame * hop_length / sr, len(labels) * hop_length / sr, int(current_label)))
    return segments


LABEL_NAMES = {0: "silence", 1: "student", 2: "teacher"}


def run_inference(model_path: str, audio_path: str, threshold: float = 0.5, kernel_size: int = 0):
    model = load_model(model_path)
    features, hop_length, sr = extract_features(audio_path)

    probas = model.predict_proba(features)  # (num_frames, 3)
    student_proba = probas[:, 1]
    if kernel_size > 0:
        student_proba = medfilt(student_proba, kernel_size=kernel_size)

    # Combine into a simple 3-way label per frame: student wins if above threshold,
    # otherwise fall back to the argmax of {silence, teacher}.
    frame_labels = np.argmax(probas, axis=1)
    frame_labels[student_proba >= threshold] = 1

    segments = frames_to_segments(frame_labels, hop_length, sr)
    return segments


def main(model_path: str, audio_path: str, threshold: float, kernel_size: int):
    segments = run_inference(model_path, audio_path, threshold=threshold, kernel_size=kernel_size)
    print(f"=== Predicted segments for {audio_path} ===")
    for start, end, label in segments:
        print(f"  [{start:6.2f}s - {end:6.2f}s] {LABEL_NAMES.get(label, label)}")
    return segments


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run XGBoost speaker segmentation on a single audio file.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--audio-path", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--kernel-size", type=int, default=0)
    args = parser.parse_args()
    main(args.model_path, args.audio_path, args.threshold, args.kernel_size)
