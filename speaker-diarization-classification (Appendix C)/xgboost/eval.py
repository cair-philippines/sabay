"""
Eval - XGBoost (MFCC baseline)

Loads a saved XGBoost model and evaluates it (PR-AUC for the learner/student
class, plus an optional saved Precision-Recall curve plot) against a
pre-computed fold parquet file (val or the held-out test set).

Usage:
    # Validation fold
    python eval.py --model-path ../../models/xgboost/xgboost_val_prauc=0.70.json \
                    --data-path ../../data/silver/xgboost-folds/fold_1_val.parquet

    # Held-out test set (only run this once, at the very end)
    python eval.py --model-path ../../models/xgboost/xgboost_val_prauc=0.70.json \
                    --data-path ../../data/silver/xgboost-folds/test.parquet \
                    --kernel-size 21 --plot-path ../../reports/xgboost_test_pr_curve.png
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import medfilt
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import plot_pr_auc, get_best_threshold_and_metrics  # noqa: E402

NUM_FEATURES = 180


def load_model(model_path: str) -> XGBClassifier:
    model = XGBClassifier()
    model.load_model(model_path)
    return model


def evaluate(model: XGBClassifier, data_path: str, kernel_size: int = 0):
    df = pd.read_parquet(data_path)
    X = df.iloc[:, :NUM_FEATURES]
    y = df.iloc[:, NUM_FEATURES]

    y_true = np.where(y == 1, 1, 0)
    y_score = model.predict_proba(X)[:, 1]

    if kernel_size > 0:
        y_score = medfilt(y_score, kernel_size=kernel_size)

    pr_auc = average_precision_score(y_true, y_score)
    best_threshold, best_precision, best_recall, best_fbeta = get_best_threshold_and_metrics(
        y_true, y_score, beta=1.0
    )
    return {
        "pr_auc": float(pr_auc),
        "best_threshold": float(best_threshold),
        "best_precision": float(best_precision),
        "best_recall": float(best_recall),
        "best_f1": float(best_fbeta),
    }, y_true, y_score


def main(model_path: str, data_path: str, kernel_size: int, plot_path: str, metrics_out: str):
    model = load_model(model_path)
    metrics, y_true, y_score = evaluate(model, data_path, kernel_size=kernel_size)

    print("=== XGBoost Evaluation ===")
    print(f"Data: {data_path}")
    print(f"Median filter kernel size: {kernel_size}")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    if metrics_out:
        os.makedirs(os.path.dirname(metrics_out) or ".", exist_ok=True)
        with open(metrics_out, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved metrics to {metrics_out}")

    if plot_path:
        os.makedirs(os.path.dirname(plot_path) or ".", exist_ok=True)
        plot_pr_auc(y_true, y_score, save_path=plot_path)
        print(f"Saved PR curve to {plot_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a saved XGBoost model.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data-path", required=True, help="Parquet file produced by prepare_data.py")
    parser.add_argument("--kernel-size", type=int, default=0, help="Median filter kernel size (0 = off)")
    parser.add_argument("--plot-path", default=None, help="Optional path to save the PR curve image")
    parser.add_argument("--metrics-out", default=None, help="Optional path to save metrics as JSON")
    args = parser.parse_args()
    main(args.model_path, args.data_path, args.kernel_size, args.plot_path, args.metrics_out)
