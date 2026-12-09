"""
Eval - Vocal Analysis Expert

Loads a saved model (from train.py) and evaluates it against a pre-computed
fold (val or the held-out test set): aggregates per-file predictions up to one
probability per learner (mean/median, from the saved best params), then
reports PR-AUC and the best F-beta threshold/precision/recall.

Usage:
    python eval.py --disorder learning_disability \
                    --model-path ../../models/vocal/learning_disability_val_prauc=0.80.pkl \
                    --data-path ../../data/silver/vocal-folds/val_folds.pkl --fold 0

    # Held-out test set (only run once, at the very end)
    python eval.py --disorder learning_disability \
                    --model-path ../../models/vocal/learning_disability_val_prauc=0.80.pkl \
                    --data-path ../../data/silver/vocal-folds/test.pkl
"""
import argparse
import json
import os
import pickle
import sys

import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import DISABILITIES, group_predictions, get_best_threshold_and_metrics  # noqa: E402
from prepare_data import FEATURE_COLS  # noqa: E402

COLS = ["lrn_idx"] + FEATURE_COLS


def load_model(model_path: str):
    with open(model_path, "rb") as f:
        return pickle.load(f)


def load_data(data_path: str, disorder: str, fold: int = None):
    with open(data_path, "rb") as f:
        data = pickle.load(f)
    if isinstance(data["X"], list):  # train_folds.pkl / val_folds.pkl
        if fold is None:
            raise ValueError("--fold is required when evaluating a *_folds.pkl file")
        return data["X"][fold][COLS], data["y"][disorder][fold]
    return data["X"][COLS], data["y"][disorder]  # test.pkl


def evaluate(model, X: pd.DataFrame, y, post_processing: str = "mean", beta: float = 1.0):
    y_pred = model.predict_proba(X.iloc[:, 1:])[:, 1]
    if post_processing:
        y_true_g, y_pred_g = group_predictions(X, y_pred, y, post_processing)
    else:
        y_true_g, y_pred_g = y, y_pred

    pr_auc = average_precision_score(y_true_g, y_pred_g)
    best_threshold, best_precision, best_recall, best_fbeta = get_best_threshold_and_metrics(
        y_true_g, y_pred_g, beta=beta
    )
    return {
        "pr_auc": float(pr_auc),
        "best_threshold": float(best_threshold),
        "best_precision": float(best_precision),
        "best_recall": float(best_recall),
        "best_f1": float(best_fbeta),
    }


def main(disorder: str, model_path: str, data_path: str, fold: int, post_processing: str, metrics_out: str):
    model = load_model(model_path)
    X, y = load_data(data_path, disorder, fold)
    metrics = evaluate(model, X, y, post_processing=post_processing)

    print("=== Vocal Expert Evaluation ===")
    print(f"Disorder: {disorder} | Data: {data_path} | post_processing: {post_processing}")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    if metrics_out:
        os.makedirs(os.path.dirname(metrics_out) or ".", exist_ok=True)
        with open(metrics_out, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved metrics to {metrics_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a saved Vocal Analysis Expert model.")
    parser.add_argument("--disorder", required=True, choices=DISABILITIES)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data-path", required=True, help="val_folds.pkl, train_folds.pkl, or test.pkl")
    parser.add_argument("--fold", type=int, default=None, help="Fold index (required for *_folds.pkl)")
    parser.add_argument("--post-processing", default="mean", choices=["mean", "median", "none"])
    parser.add_argument("--metrics-out", default=None)
    args = parser.parse_args()
    pp = None if args.post_processing == "none" else args.post_processing
    main(args.disorder, args.model_path, args.data_path, args.fold, pp, args.metrics_out)
