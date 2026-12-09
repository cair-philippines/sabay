"""
Inference - Vocal Analysis Expert

Runs a trained model on one learner's set of raw task recordings end-to-end:
vocal feature extraction per file -> per-file probability -> per-learner
aggregation (mean/median) -> thresholded risk classification.

Usage:
    python infer.py --disorder learning_disability \
                     --model-path ../../models/vocal/learning_disability_val_prauc=0.80.pkl \
                     --learner-dir /path/to/learner_session_folder \
                     --threshold 0.5 --post-processing mean
"""
import argparse
import glob
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import DISABILITIES  # noqa: E402
from prepare_data import get_vocal_features, FEATURE_COLS  # noqa: E402

COLS = FEATURE_COLS


def load_model(model_path: str):
    with open(model_path, "rb") as f:
        return pickle.load(f)


def collect_learner_files(learner_dir: str):
    """
    Finds every (audio_path, json_path, task, task_phase) tuple for a learner's
    session folder, matching the notebook's `session_<id>-<task>-<task_id>-<phase>.wav` naming.
    """
    entries = []
    for audio_path in sorted(glob.glob(os.path.join(learner_dir, "*.wav"))):
        match = re.search(r"session_\d+_\d+-\d-(\d)-(\d)\.wav", audio_path)
        if not match:
            continue
        task = int(match.group(1))
        task_phase = match.group(2)
        if task == 5:
            continue  # not used by any base learner
        json_path = str(Path(audio_path).with_suffix(".json"))
        if not os.path.exists(json_path):
            continue
        entries.append((audio_path, json_path, task, task_phase))
    return entries


def run_inference(model, learner_dir: str, post_processing: str = "mean", threshold: float = 0.5):
    entries = collect_learner_files(learner_dir)
    if not entries:
        raise FileNotFoundError(f"No task recordings found in {learner_dir}")

    rows = []
    for audio_path, json_path, task, task_phase in entries:
        features = get_vocal_features(audio_path, json_path, task, task_phase)
        rows.append(features)

    X = pd.DataFrame(rows, columns=COLS)
    y_pred = model.predict_proba(X)[:, 1]

    if post_processing == "mean":
        proba = float(np.mean(y_pred))
    elif post_processing == "median":
        proba = float(np.median(y_pred))
    else:
        proba = float(np.mean(y_pred))

    risk = proba >= threshold
    return proba, risk, y_pred


def main(disorder: str, model_path: str, learner_dir: str, post_processing: str, threshold: float):
    model = load_model(model_path)
    proba, risk, per_file = run_inference(model, learner_dir, post_processing=post_processing, threshold=threshold)

    print(f"=== Vocal Expert inference for {learner_dir} ===")
    print(f"Disorder: {disorder}")
    print(f"Per-file probabilities: {per_file}")
    print(f"Aggregated probability ({post_processing}): {proba:.4f}")
    print(f"Risk classification (threshold={threshold}): {'AT RISK' if risk else 'not at risk'}")
    return proba, risk


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Vocal Analysis Expert inference for one learner.")
    parser.add_argument("--disorder", required=True, choices=DISABILITIES)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--learner-dir", required=True, help="Folder containing the learner's task .wav/.json files")
    parser.add_argument("--post-processing", default="mean", choices=["mean", "median"])
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    main(args.disorder, args.model_path, args.learner_dir, args.post_processing, args.threshold)
