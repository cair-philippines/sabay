"""
Train - Articulation Analysis Expert

Grid-searches 4 model families (lasso, svm, random_forest, xgboost) x 3
post-processing strategies (none, per-learner mean, per-learner median) across
the 5 pre-computed folds for ONE disorder at a time, logs every run to MLflow,
then refits the best-found configuration on the pooled train+val data and
saves the model + its parameters/metrics.

Requires `prepare_data.py` to have been run first.

Usage:
    python train.py --disorder learning_disability --fold-dir ../../data/silver/articulation-folds \
                     --output-dir ../../models/articulation --model lasso svm random_forest xgboost
"""
import argparse
import json
import os
import pickle
import sys

import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import set_seed, SEED, DISABILITIES, train_and_validate_model, fit_final_model  # noqa: E402
from prepare_data import FEATURE_COLS  # noqa: E402

COLS = ["lrn_idx"] + FEATURE_COLS
MODEL_NAMES = ["lasso", "svm", "random_forest", "xgboost"]


def load_folds(fold_dir: str, disorder: str):
    with open(os.path.join(fold_dir, "train_folds.pkl"), "rb") as f:
        train_data = pickle.load(f)
    with open(os.path.join(fold_dir, "val_folds.pkl"), "rb") as f:
        val_data = pickle.load(f)

    training_folds = [[X[COLS], y] for X, y in zip(train_data["X"], train_data["y"][disorder])]
    val_folds = [[X[COLS], y] for X, y in zip(val_data["X"], val_data["y"][disorder])]
    return training_folds, val_folds


def main(disorder: str, fold_dir: str, output_dir: str, models: list, use_mlflow: bool, seed: int = SEED):
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    if use_mlflow:
        import mlflow

        mlflow.set_experiment(f"Articulation_Features_{disorder}_Classification")

    training_folds, val_folds = load_folds(fold_dir, disorder)

    all_results = []
    for model_name in models:
        print(f"=== Grid-searching {model_name} ===")
        exp_name = f"{model_name}_{disorder}_articulation_features"
        results = train_and_validate_model(
            training_folds, val_folds, model_name=model_name, exp_name=exp_name, use_mlflow=use_mlflow
        )
        for r in results:
            r["model_name"] = model_name
        all_results.extend(results)
        best_this_model = max(results, key=lambda r: r["val_prauc_mean"])
        print(f"  Best {model_name}: val_prauc={best_this_model['val_prauc_mean']:.4f} params={best_this_model['params']}")

    best = max(all_results, key=lambda r: r["val_prauc_mean"])
    print("\n=== Overall best ===")
    print(best)

    print("\nRefitting best model on pooled train+val data...")
    X_pool = pd.concat([X for X, _ in training_folds] + [X for X, _ in val_folds], axis=0).reset_index(drop=True)
    y_pool = pd.concat([y for _, y in training_folds] + [y for _, y in val_folds], axis=0).reset_index(drop=True)

    fit_params = {k: v for k, v in best["params"].items() if k not in ("model", "post_processing")}
    final_model = fit_final_model(best["model_name"], fit_params, X_pool, y_pool, seed=seed)

    model_path = os.path.join(output_dir, f"{disorder}_val_prauc={best['val_prauc_mean']:.4f}.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(final_model, f)
    print(f"Saved model to {model_path}")

    metrics_path = os.path.join(output_dir, f"{disorder}_best_params_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "best_params": best["params"],
                "model_name": best["model_name"],
                "val_prauc_mean": best["val_prauc_mean"],
                "val_prauc_std": best["val_prauc_std"],
                "model_path": model_path,
                "cols": COLS,
            },
            f,
            indent=2,
        )
    print(f"Saved metrics/params to {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Grid-search and train the Articulation Analysis Expert.")
    parser.add_argument("--disorder", required=True, choices=DISABILITIES)
    parser.add_argument("--fold-dir", default="../../data/silver/articulation-folds")
    parser.add_argument("--output-dir", default="../../models/articulation")
    parser.add_argument("--model", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES,
                         help="Which model families to grid-search (default: all 4)")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    main(args.disorder, args.fold_dir, args.output_dir, args.model, not args.no_mlflow, args.seed)
