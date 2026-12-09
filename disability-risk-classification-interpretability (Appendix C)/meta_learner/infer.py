"""
Inference - Meta-learner (Congregation of Experts), end-to-end

Runs a new learner's raw task recordings through all 4 base experts (vocal,
prosody, articulation, MFCC), using each feature-set's saved 5-fold weighted
expert ensemble (from this directory's `prepare_data.py`) -- NOT a separately
pooled model -- then feeds the 4 weighted-ensemble probabilities into the
meta-model and reports the final risk classification.

Using the same fold-ensemble here as during meta-learner training matters:
the meta-model's weights were fit against probabilities produced by
never-seen-this-learner fold experts (see `prepare_data.py`), so it should be
fed that same kind of probability at inference time, not a probability from a
differently-trained pooled model.

Each base learner's own feature-extraction code (`<feature>/prepare_data.py`)
is loaded directly via `importlib` under a private alias -- since every base
learner directory has its own flat, identically-named `prepare_data.py`, a
plain `import prepare_data` from here would silently collide across feature
sets (Python caches modules by name in `sys.modules`).

Requires this directory's `prepare_data.py` (for the saved fold-expert
ensembles) and `train.py` (for the saved meta-model + threshold) to have been
run first.

Usage:
    python infer.py --disorder learning_disability \
                     --learner-dir /path/to/learner_session_folder \
                     --experts-dir ../../data/silver/meta-learner-folds/experts \
                     --meta-model ../../models/meta_learner/learning_disability_meta_model_val_prauc=0.85.pkl \
                     --meta-threshold-json ../../models/meta_learner/learning_disability_best_params_metrics.json
"""
import argparse
import glob
import importlib.util
import json
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import DISABILITIES  # noqa: E402

FEATURE_SETS = ["vocal", "prosody", "articulation", "mfcc"]
PROBA_COLS = [f"{fs}_proba" for fs in FEATURE_SETS]
_FEATURE_DIRS = {"vocal": "vocal", "prosody": "prosody", "articulation": "articulation", "mfcc": "MFCC"}

_MODULES = {}


# ---------------------------------------------------------------------------
# Loading each base learner's own feature-extraction code without collisions
# (every feature-set directory has an identically-named flat prepare_data.py)
# ---------------------------------------------------------------------------
def _load_prepare_data_module(feature_set: str):
    module_name = f"_{feature_set}_prepare_data"
    path = os.path.join(os.path.dirname(__file__), "..", _FEATURE_DIRS[feature_set], "prepare_data.py")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _get_module(feature_set: str):
    if feature_set not in _MODULES:
        _MODULES[feature_set] = _load_prepare_data_module(feature_set)
    return _MODULES[feature_set]


def load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_fold_ensemble(experts_dir: str, disability: str, feature_set: str):
    """Loads one feature-set's 5 saved fold-Experts + their per-fold weights (from meta_learner/prepare_data.py)."""
    feature_dir = os.path.join(experts_dir, disability, feature_set)
    with open(os.path.join(feature_dir, "weights.json"), "r") as f:
        weights = json.load(f)["weights"]

    experts = []
    for n in range(1, len(weights) + 1):
        experts.append(load_pickle(os.path.join(feature_dir, f"fold_{n}_expert.pkl")))
    return experts, weights


def weighted_ensemble_proba(experts: list, weights: list, X: pd.DataFrame) -> float:
    """Sums each fold-expert's own aggregated probability for this one learner, weighted by fold performance."""
    total = 0.0
    for expert, weight in zip(experts, weights):
        total += float(expert.predict_proba(X).iloc[0]) * weight
    return total


# ---------------------------------------------------------------------------
# Feature extraction for one learner's raw audio
# ---------------------------------------------------------------------------
def collect_learner_files(learner_dir: str, tasks_allowed=(1, 2, 3, 4)):
    entries = []
    for audio_path in sorted(glob.glob(os.path.join(learner_dir, "*.wav"))):
        match = re.search(r"session_\d+_\d+-\d-(\d)-(\d)\.wav", audio_path)
        if not match:
            continue
        task = int(match.group(1))
        if task not in tasks_allowed:
            continue
        task_id_match = re.search(r"session_\d+_\d+-\d-(\d-\d)\.wav", audio_path)
        task_id = task_id_match.group(1) if task_id_match else None
        task_phase = match.group(2)
        json_path = str(Path(audio_path).with_suffix(".json"))
        if not os.path.exists(json_path):
            continue
        entries.append((audio_path, json_path, task, task_phase, task_id))
    return entries


def extract_features_for_learner(feature_set: str, learner_dir: str, transcripts: dict = None) -> pd.DataFrame:
    """Extracts one row per task recording for a learner, with a dummy lrn_idx=0 column prepended
    (Expert.predict_proba expects `cols[0] == "lrn_idx"` to group/aggregate by learner)."""
    module = _get_module(feature_set)

    if feature_set == "vocal":
        entries = collect_learner_files(learner_dir)
        rows = [module.get_vocal_features(a, j, t, p) for a, j, t, p, _ in entries]
        X = pd.DataFrame(rows, columns=module.FEATURE_COLS)

    elif feature_set == "prosody":
        entries = collect_learner_files(learner_dir)
        rows = [module.get_prosody_features(a, j, t, p) for a, j, t, p, _ in entries]
        X = pd.DataFrame(rows, columns=module.FEATURE_COLS)

    elif feature_set == "mfcc":
        entries = collect_learner_files(learner_dir)
        rows = [module.get_mfccs_features(a, j, t, p) for a, j, t, p, _ in entries]
        X = pd.DataFrame(rows, columns=module.FEATURE_COLS)

    elif feature_set == "articulation":
        from scipy.spatial import ConvexHull

        entries = collect_learner_files(learner_dir, tasks_allowed=(3, 4))
        transcripts = transcripts or {}
        rows, bark_points = [], []
        for audio_path, json_path, task, task_phase, task_id in entries:
            f1_mean, f2_mean, f1_std, f2_std = module.get_formant_features(audio_path, json_path, task, task_phase)[:4]
            bark_point = module.get_both_bark_formant_1_and_2(audio_path, json_path)
            if isinstance(bark_point, tuple):
                bark_points.append(bark_point)

            lev_dist = module.compute_lev_dist(transcripts.get(task_id), task_id)
            if lev_dist == -1:
                lev_dist = module.NOT_SPOKEN_SENTINEL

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

        X = pd.DataFrame(rows, columns=module.FEATURE_COLS)

    else:
        raise ValueError(f"Unknown feature_set: {feature_set!r}")

    if X.empty:
        raise FileNotFoundError(f"No usable recordings found in {learner_dir} for the {feature_set} expert")

    X.insert(0, "lrn_idx", 0)  # single learner -> a constant dummy id for Expert's groupby aggregation
    return X


def get_base_expert_probability(feature_set: str, experts_dir: str, disability: str, learner_dir: str,
                                 transcripts: dict = None) -> float:
    experts, weights = load_fold_ensemble(experts_dir, disability, feature_set)
    X = extract_features_for_learner(feature_set, learner_dir, transcripts=transcripts)
    return weighted_ensemble_proba(experts, weights, X)


def main(disorder, learner_dir, experts_dir, meta_model_path, meta_threshold_json, transcripts_json):
    meta_model = load_pickle(meta_model_path)

    with open(meta_threshold_json, "r") as f:
        threshold = json.load(f)["binary_threshold"]

    transcripts = None
    if transcripts_json and os.path.exists(transcripts_json):
        with open(transcripts_json, "r") as f:
            transcripts = json.load(f)

    probas = {}
    for feature_set in FEATURE_SETS:
        proba = get_base_expert_probability(feature_set, experts_dir, disorder, learner_dir, transcripts=transcripts)
        probas[f"{feature_set}_proba"] = proba
        print(f"  {feature_set}_proba: {proba:.4f}")

    X_meta = pd.DataFrame([probas])[PROBA_COLS]
    meta_score = float(meta_model.predict_proba(X_meta)[:, 1][0])
    risk = meta_score >= threshold

    print(f"\n=== Meta-learner inference for {learner_dir} ===")
    print(f"Disorder: {disorder}")
    print(f"Base-expert probabilities: {probas}")
    print(f"Meta-learner probability: {meta_score:.4f}")
    print(f"Risk classification (threshold={threshold}): {'AT RISK' if risk else 'not at risk'}")
    return meta_score, risk


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the full base-experts + meta-learner system on one learner.")
    parser.add_argument("--disorder", required=True, choices=DISABILITIES)
    parser.add_argument("--learner-dir", required=True, help="Folder containing the learner's task .wav/.json files")
    parser.add_argument("--experts-dir", required=True,
                         help="The 'experts' directory produced by meta_learner/prepare_data.py "
                              "(contains <disability>/<feature_set>/fold_N_expert.pkl + weights.json)")
    parser.add_argument("--meta-model", required=True)
    parser.add_argument("--meta-threshold-json", required=True, help="The *_best_params_metrics.json from train.py")
    parser.add_argument("--transcripts-json", default=None,
                         help="Optional JSON {task_id: transcript} for the articulation expert's lev_dist feature")
    args = parser.parse_args()

    main(args.disorder, args.learner_dir, args.experts_dir, args.meta_model, args.meta_threshold_json,
         args.transcripts_json)
