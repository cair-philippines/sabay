"""
Inference - Articulation Analysis Expert

Runs a trained model on one learner's task-3/4 (word repetition) recordings
end-to-end: formant feature extraction -> per-learner Bark-scale vowel-space
convex hull -> optional Levenshtein transcript distance -> per-file
probability -> per-learner aggregation -> thresholded risk classification.

Usage:
    python infer.py --disorder learning_disability \
                     --model-path ../../models/articulation/learning_disability_val_prauc=0.75.pkl \
                     --learner-dir /path/to/learner_session_folder \
                     --transcripts-json /path/to/transcripts.json \
                     --threshold 0.5 --post-processing mean
"""
import argparse
import glob
import json
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import DISABILITIES  # noqa: E402
from prepare_data import (  # noqa: E402
    get_formant_features,
    get_both_bark_formant_1_and_2,
    compute_lev_dist,
    NOT_SPOKEN_SENTINEL,
    FEATURE_COLS,
)

COLS = FEATURE_COLS


def load_model(model_path: str):
    with open(model_path, "rb") as f:
        return pickle.load(f)


def collect_learner_files(learner_dir: str):
    """Only tasks 3/4 (word-repetition) are used by the Articulation Expert."""
    entries = []
    for audio_path in sorted(glob.glob(os.path.join(learner_dir, "*.wav"))):
        match = re.search(r"session_\d+_\d+-\d-(\d)-(\d)\.wav", audio_path)
        if not match:
            continue
        task = int(match.group(1))
        if task not in (3, 4):
            continue
        task_id_match = re.search(r"session_\d+_\d+-\d-(\d-\d)\.wav", audio_path)
        task_id = task_id_match.group(1)
        task_phase = match.group(2)
        json_path = str(Path(audio_path).with_suffix(".json"))
        if not os.path.exists(json_path):
            continue
        entries.append((audio_path, json_path, task, task_phase, task_id))
    return entries


def run_inference(model, learner_dir: str, transcripts: dict = None,
                   post_processing: str = "mean", threshold: float = 0.5):
    entries = collect_learner_files(learner_dir)
    if not entries:
        raise FileNotFoundError(f"No task-3/4 recordings found in {learner_dir}")
    transcripts = transcripts or {}

    rows = []
    bark_points = []
    for audio_path, json_path, task, task_phase, task_id in entries:
        f1_mean, f2_mean, f1_std, f2_std = get_formant_features(audio_path, json_path, task, task_phase)[:4]
        bark_point = get_both_bark_formant_1_and_2(audio_path, json_path)
        if isinstance(bark_point, tuple):
            bark_points.append(bark_point)

        lev_dist = compute_lev_dist(transcripts.get(task_id), task_id)
        if lev_dist == -1:
            lev_dist = NOT_SPOKEN_SENTINEL

        task_arr = [1 if task == t else 0 for t in (1, 2, 3, 4)]
        part_arr = [1 if task_phase == p else 0 for p in ("0", "1", "2", "3", "4")]
        rows.append([f1_mean, f2_mean, f1_std, f2_std, None, None, lev_dist] + task_arr + part_arr)

    if len(bark_points) >= 3:
        hull = ConvexHull(np.array(bark_points))
        perim_chull, area_chull = hull.area, hull.volume
    else:
        perim_chull, area_chull = -1, -1
    for row in rows:
        row[4] = perim_chull
        row[5] = area_chull

    X = pd.DataFrame(rows, columns=COLS)
    y_pred = model.predict_proba(X)[:, 1]

    proba = float(np.median(y_pred)) if post_processing == "median" else float(np.mean(y_pred))
    risk = proba >= threshold
    return proba, risk, y_pred


def main(disorder, model_path, learner_dir, transcripts_json, post_processing, threshold):
    model = load_model(model_path)
    transcripts = None
    if transcripts_json and os.path.exists(transcripts_json):
        with open(transcripts_json, "r") as f:
            transcripts = json.load(f)  # {"3-0": "bukirin", ...}

    proba, risk, per_file = run_inference(
        model, learner_dir, transcripts=transcripts, post_processing=post_processing, threshold=threshold
    )

    print(f"=== Articulation Expert inference for {learner_dir} ===")
    print(f"Disorder: {disorder}")
    print(f"Per-file probabilities: {per_file}")
    print(f"Aggregated probability ({post_processing}): {proba:.4f}")
    print(f"Risk classification (threshold={threshold}): {'AT RISK' if risk else 'not at risk'}")
    return proba, risk


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Articulation Analysis Expert inference for one learner.")
    parser.add_argument("--disorder", required=True, choices=DISABILITIES)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--learner-dir", required=True, help="Folder containing the learner's task .wav/.json files")
    parser.add_argument("--transcripts-json", default=None,
                         help="Optional JSON {task_id: transcript} for the lev_dist feature")
    parser.add_argument("--post-processing", default="mean", choices=["mean", "median"])
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    main(args.disorder, args.model_path, args.learner_dir, args.transcripts_json,
         args.post_processing, args.threshold)
