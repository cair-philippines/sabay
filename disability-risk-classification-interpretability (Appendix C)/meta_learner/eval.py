"""
Eval - Meta-learner (Congregation of Experts), end-to-end

Evaluates the FULL system on the held-out test set: loads each base
feature-set's saved 5-fold weighted expert ensemble (saved by this
directory's `prepare_data.py`) plus the meta-model (saved by this directory's
`train.py`), predicts each base expert's per-learner probability on the test
set's features, feeds those 4 probabilities into the meta-model, and reports
PR-AUC + best-threshold precision/recall/F1.

Uses the SAME 5-fold-per-feature ensembles that `prepare_data.py` trained to
build the meta-learner's OOF training data -- not a separately pooled model.
The meta-learner's weights were fit against probabilities produced by
never-seen-this-learner fold experts, so evaluation/inference must feed it
probabilities from that same kind of model; swapping in a differently-trained
pooled model would create a distribution mismatch between what the
meta-learner learned to expect and what it actually receives.

Requires every base learner's `prepare_data.py` (for `test.pkl`), this
directory's `prepare_data.py` (for the saved fold-expert ensembles), and this
directory's `train.py` (for the saved meta-model), to have been run first.

Usage:
    python eval.py --disorder learning_disability \
                    --experts-dir ../../data/silver/meta-learner-folds/experts \
                    --meta-model ../../models/meta_learner/learning_disability_meta_model_val_prauc=0.85.pkl \
                    --meta-threshold-json ../../models/meta_learner/learning_disability_best_params_metrics.json \
                    --vocal-test ../../data/silver/vocal-folds/test.pkl \
                    --prosody-test ../../data/silver/prosody-folds/test.pkl \
                    --articulation-test ../../data/silver/articulation-folds/test.pkl \
                    --mfcc-test ../../data/silver/mfcc-folds/test.pkl
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import DISABILITIES  # noqa: E402

FEATURE_SETS = ["vocal", "prosody", "articulation", "mfcc"]
PROBA_COLS = [f"{fs}_proba" for fs in FEATURE_SETS]


def load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_fold_ensemble(experts_dir: str, disability: str, feature_set: str):
    """Loads one feature-set's 5 saved fold-Experts + their per-fold weights."""
    feature_dir = os.path.join(experts_dir, disability, feature_set)
    with open(os.path.join(feature_dir, "weights.json"), "r") as f:
        weights = json.load(f)["weights"]

    experts = []
    for n in range(1, len(weights) + 1):
        experts.append(load_pickle(os.path.join(feature_dir, f"fold_{n}_expert.pkl")))
    return experts, weights


def weighted_ensemble_proba(experts: list, weights: list, X: pd.DataFrame) -> pd.Series:
    """
    Sums each fold-expert's own (already per-learner-aggregated) probability,
    weighted by that fold's validation performance -- mirrors the notebook's
    `get_weighted_score_given_expert`. Every fold expert is scored on the SAME
    full test set here, so their outputs share the same lrn_idx index and a
    plain weighted sum (no fill_value needed) is correct.
    """
    total = None
    for expert, weight in zip(experts, weights):
        weighted = expert.predict_proba(X) * weight
        total = weighted if total is None else total + weighted
    return total


def group_ground_truth(X: pd.DataFrame, y_true) -> pd.Series:
    """Per-learner ground truth (constant within a learner, so mean just recovers the label)."""
    y_series = pd.Series(np.asarray(y_true), name="y_true")
    Xy = pd.concat((X.reset_index(drop=True), y_series), axis=1)
    return Xy.groupby("lrn_idx")["y_true"].mean()


def build_test_features(experts_dir: str, test_data: dict, disability: str):
    """Builds the [lrn_idx, vocal_proba, ..., label] test table for the meta-model."""
    probas = {}
    y_true = None
    for feature_set in FEATURE_SETS:
        experts, weights = load_fold_ensemble(experts_dir, disability, feature_set)
        X_test = test_data[feature_set]["X"][experts[0].cols]
        y_test = test_data[feature_set]["y"][disability]

        probas[feature_set] = weighted_ensemble_proba(experts, weights, X_test)
        if y_true is None:
            # ground truth is constant per learner, so any feature set's grouped mean recovers it
            y_true = group_ground_truth(X_test, y_test)

    df = pd.DataFrame({f"{fs}_proba": probas[fs] for fs in FEATURE_SETS})
    df["label"] = y_true
    n_before = len(df)
    df = df.dropna()
    if len(df) < n_before:
        print(f"Dropped {n_before - len(df)} test learner(s) missing one or more base-expert probabilities")
    return df


def main(disorder, experts_dir, test_paths, meta_model_path, meta_threshold_json, metrics_out):
    test_data = {fs: load_pickle(test_paths[fs]) for fs in FEATURE_SETS}
    meta_model = load_pickle(meta_model_path)

    with open(meta_threshold_json, "r") as f:
        threshold = json.load(f)["binary_threshold"]

    df = build_test_features(experts_dir, test_data, disorder)
    y_true = df["label"]
    y_score = meta_model.predict_proba(df[PROBA_COLS])[:, 1]
    y_binary = (y_score >= threshold).astype(int)

    metrics = {
        "test_prauc": float(average_precision_score(y_true, y_score)),
        "test_precision": float(precision_score(y_true, y_binary)),
        "test_recall": float(recall_score(y_true, y_binary)),
        "test_f1_score": float(f1_score(y_true, y_binary)),
        "threshold": float(threshold),
        "n_learners": int(len(df)),
    }

    print(f"=== End-to-end Meta-learner Evaluation ({disorder}) ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    if metrics_out:
        os.makedirs(os.path.dirname(metrics_out) or ".", exist_ok=True)
        with open(metrics_out, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved metrics to {metrics_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the full base-experts + meta-learner system on the test set.")
    parser.add_argument("--disorder", required=True, choices=DISABILITIES)
    parser.add_argument("--experts-dir", required=True,
                         help="The 'experts' directory produced by meta_learner/prepare_data.py "
                              "(contains <disability>/<feature_set>/fold_N_expert.pkl + weights.json)")
    parser.add_argument("--meta-model", required=True)
    parser.add_argument("--meta-threshold-json", required=True, help="The *_best_params_metrics.json from train.py")
    parser.add_argument("--vocal-test", default="../../data/silver/vocal-folds/test.pkl")
    parser.add_argument("--prosody-test", default="../../data/silver/prosody-folds/test.pkl")
    parser.add_argument("--articulation-test", default="../../data/silver/articulation-folds/test.pkl")
    parser.add_argument("--mfcc-test", default="../../data/silver/mfcc-folds/test.pkl")
    parser.add_argument("--metrics-out", default=None)
    args = parser.parse_args()

    test_paths = {
        "vocal": args.vocal_test, "prosody": args.prosody_test,
        "articulation": args.articulation_test, "mfcc": args.mfcc_test,
    }
    main(args.disorder, args.experts_dir, test_paths, args.meta_model, args.meta_threshold_json, args.metrics_out)
