"""
Train - Meta-learner (Congregation of Experts)

Grid-searches a no-intercept Logistic Regression meta-model (penalty in
{l1, l2, elasticnet, none} x C x l1_ratio x max_iter) over the OOF base-expert
probability features built by `prepare_data.py`, for ONE disorder at a time.
Refits the best-found configuration on the pooled train+val data and saves
the meta-model + its best F1 threshold.

`fit_intercept=False` matches the notebook's meta-learner setup: with 4
probability features already centered around each base expert's own decision
boundary, the intercept is dropped so the meta-model learns a pure weighted
combination of the base experts' probabilities.

Requires `prepare_data.py` to have been run first.

Usage:
    python train.py --disorder learning_disability \
                     --fold-dir ../../data/silver/meta-learner-folds \
                     --output-dir ../../models/meta_learner
"""
import argparse
import itertools
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import set_seed, SEED, DISABILITIES, compute_weights, get_best_threshold_and_metrics  # noqa: E402

PROBA_COLS = ["vocal_proba", "prosody_proba", "articulation_proba", "mfcc_proba"]

GRID = {
    "penalty": ["l1", "l2", "elasticnet", None],
    "C": [0.001, 0.01, 0.1, 1.0, 10.0],
    "l1_ratio": [0.2, 0.4, 0.6, 0.8],
    "max_iter": [500, 1000],
}


def load_folds(fold_dir: str, disorder: str):
    with open(os.path.join(fold_dir, f"{disorder}_train_folds.pkl"), "rb") as f:
        training_folds = pickle.load(f)
    with open(os.path.join(fold_dir, f"{disorder}_val_folds.pkl"), "rb") as f:
        val_folds = pickle.load(f)
    return training_folds, val_folds


def _build_model(penalty, C, l1_ratio, max_iter, class_weight_dict, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    kwargs = dict(
        penalty=penalty,
        solver="saga",
        class_weight=class_weight_dict,
        max_iter=max_iter,
        C=C,
        fit_intercept=False,
        random_state=seed,
    )
    if penalty == "elasticnet":
        kwargs["l1_ratio"] = l1_ratio
    return Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(**kwargs))])


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def grid_search(training_folds, val_folds, use_mlflow: bool, seed: int = SEED):
    from sklearn.metrics import average_precision_score

    if use_mlflow:
        import mlflow

    results = []
    combos = list(itertools.product(GRID["penalty"], GRID["C"], GRID["l1_ratio"], GRID["max_iter"]))
    for strategy in ["balanced", "sqrt"]:
        for penalty, C, l1_ratio, max_iter in combos:
            params = {
                "penalty": penalty, "weight_strategy": strategy, "C": C, "l1_ratio": l1_ratio, "max_iter": max_iter,
            }
            train_praucs, val_praucs = [], []
            run_ctx = mlflow.start_run(run_name=f"metalearner_{len(results) + 1}") if use_mlflow else _NullCtx()
            with run_ctx:
                for (X_train, y_train), (X_val, y_val) in zip(training_folds, val_folds):
                    class_weight_dict, _ = compute_weights(y_train, strategy=strategy)
                    model = _build_model(penalty, C, l1_ratio, max_iter, class_weight_dict, seed)
                    model.fit(X_train[PROBA_COLS], y_train)

                    y_pred_train = model.predict_proba(X_train[PROBA_COLS])[:, 1]
                    y_pred_val = model.predict_proba(X_val[PROBA_COLS])[:, 1]

                    train_praucs.append(average_precision_score(y_train, y_pred_train))
                    val_praucs.append(average_precision_score(y_val, y_pred_val))
                    if use_mlflow:
                        mlflow.log_metric("training_prauc", train_praucs[-1])
                        mlflow.log_metric("validation_prauc", val_praucs[-1])

                if use_mlflow:
                    mlflow.log_params(params)
                    mlflow.log_metric("mean_validation_prauc", float(np.mean(val_praucs)))
                    if len(val_praucs) > 1:
                        mlflow.log_metric("std_validation_prauc", float(np.std(val_praucs, ddof=1)))

            results.append(
                {
                    "params": params,
                    "val_prauc_mean": float(np.mean(val_praucs)),
                    "val_prauc_std": float(np.std(val_praucs, ddof=1)) if len(val_praucs) > 1 else 0.0,
                }
            )
    return results


def main(disorder: str, fold_dir: str, output_dir: str, use_mlflow: bool, beta: float, seed: int = SEED):
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    if use_mlflow:
        import mlflow

        mlflow.set_experiment(f"MetaLearner_{disorder}_Classification")

    training_folds, val_folds = load_folds(fold_dir, disorder)

    print("Grid-searching meta-learner (no-intercept logistic regression)...")
    results = grid_search(training_folds, val_folds, use_mlflow=use_mlflow, seed=seed)
    best = max(results, key=lambda r: r["val_prauc_mean"])
    print("\n=== Best meta-learner config ===")
    print(best)

    print("\nRefitting best config on pooled train+val data...")
    X_pool = pd.concat([X for X, _ in training_folds] + [X for X, _ in val_folds], axis=0).reset_index(drop=True)
    y_pool = pd.concat([y for _, y in training_folds] + [y for _, y in val_folds], axis=0).reset_index(drop=True)

    class_weight_dict, _ = compute_weights(y_pool, strategy=best["params"]["weight_strategy"])
    final_model = _build_model(
        best["params"]["penalty"], best["params"]["C"],
        best["params"]["l1_ratio"], best["params"]["max_iter"], class_weight_dict, seed,
    )
    final_model.fit(X_pool[PROBA_COLS], y_pool)

    y_pool_pred = final_model.predict_proba(X_pool[PROBA_COLS])[:, 1]
    best_threshold, best_precision, best_recall, best_fbeta = get_best_threshold_and_metrics(y_pool, y_pool_pred, beta=beta)

    model_path = os.path.join(output_dir, f"{disorder}_meta_model_val_prauc={best['val_prauc_mean']:.4f}.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(final_model, f)
    print(f"Saved meta-model to {model_path}")

    metrics_path = os.path.join(output_dir, f"{disorder}_best_params_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "best_params": best["params"],
                "val_prauc_mean": best["val_prauc_mean"],
                "val_prauc_std": best["val_prauc_std"],
                "binary_threshold": float(best_threshold),
                "pooled_precision_at_threshold": float(best_precision),
                "pooled_recall_at_threshold": float(best_recall),
                "pooled_f1_at_threshold": float(best_fbeta),
                "model_path": model_path,
                "proba_cols": PROBA_COLS,
            },
            f,
            indent=2,
        )
    print(f"Saved metrics/params/threshold to {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Grid-search and train the meta-learner.")
    parser.add_argument("--disorder", required=True, choices=DISABILITIES)
    parser.add_argument("--fold-dir", default="../../data/silver/meta-learner-folds")
    parser.add_argument("--output-dir", default="../../models/meta_learner")
    parser.add_argument("--beta", type=float, default=1.0, help="F-beta for threshold selection")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    main(args.disorder, args.fold_dir, args.output_dir, not args.no_mlflow, args.beta, args.seed)
