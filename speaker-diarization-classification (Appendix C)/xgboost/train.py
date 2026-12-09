"""
Train - XGBoost (MFCC baseline)

Runs a grid search over XGBoost hyperparameters (+ an optional median-filter
post-processing kernel) across the 5 pre-computed folds, tracks mean/std
validation PR-AUC (learner/student class) per hyperparameter combination, then
refits the best combination on the full train+val data and saves the model.

Requires `prepare_data.py` to have been run first (expects
`<fold-dir>/fold_{n}_train.parquet` / `fold_{n}_val.parquet`).

Usage:
    python train.py --fold-dir ../../data/silver/xgboost-folds \
                     --output-dir ../../models/xgboost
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
from utils import set_seed, SEED  # noqa: E402

NUM_FEATURES = 180  # 36 (MFCC + delta + delta-delta) * 5-frame context window

# Grid mirrors the notebook's baseline sweep. multi:softprob w/ 3 classes:
# 0 = Silence, 1 = Student/learner, 2 = Teacher.
PARAM_GRID = {
    "booster": ["gbtree"],
    "n_estimators": [300, 600],
    "learning_rate": [0.01, 0.1, 0.3],
    "gamma": [0, 0.5],
    "max_depth": [6, 8],
    "subsample": [0.5, 0.8],
}
KERNEL_SIZES = [0, 21, 31]  # 0 = no median filtering


def load_fold(fold_dir: str, n: int, split: str) -> pd.DataFrame:
    path = os.path.join(fold_dir, f"fold_{n}_{split}.parquet")
    return pd.read_parquet(path)


def iter_param_grid(grid: dict):
    """Yields every combination of hyperparameters in `grid` as a dict."""
    import itertools

    keys = list(grid.keys())
    for values in itertools.product(*[grid[k] for k in keys]):
        yield dict(zip(keys, values))


def run_grid_search(fold_dir: str, n_folds: int = 5, seed: int = SEED):
    dict_val_prauc = {}

    for n in range(1, n_folds + 1):
        print(f"Training XGBoost given fold {n}/{n_folds}")
        df_train = load_fold(fold_dir, n, "train")
        df_val = load_fold(fold_dir, n, "val")

        X_train = df_train.iloc[:, :NUM_FEATURES].reset_index(drop=True)
        y_train = df_train.iloc[:, NUM_FEATURES].reset_index(drop=True)
        X_val = df_val.iloc[:, :NUM_FEATURES].reset_index(drop=True)
        y_val = df_val.iloc[:, NUM_FEATURES].reset_index(drop=True)

        for current_params in iter_param_grid(PARAM_GRID):
            xgbc = XGBClassifier(
                objective="multi:softprob",
                tree_method="hist",
                eval_metric="aucpr",
                seed=seed,
                random_state=seed,
                seed_per_iteration=True,
                num_class=3,  # Silence - 0, Student - 1, Teacher - 2
                multi_strategy="one_output_per_tree",
                **current_params,
            )
            xgbc.fit(X_train, y_train)
            probas_train = xgbc.predict_proba(X_train)[:, 1]
            probas_val = xgbc.predict_proba(X_val)[:, 1]

            y_train_true = np.where(y_train == 1, 1, 0)
            y_val_true = np.where(y_val == 1, 1, 0)

            for kernel_size in KERNEL_SIZES:
                params_with_kernel = {**current_params, "kernel_size": kernel_size}
                if kernel_size > 0:
                    probas_train_k = medfilt(probas_train, kernel_size=kernel_size)
                    probas_val_k = medfilt(probas_val, kernel_size=kernel_size)
                else:
                    probas_train_k = probas_train
                    probas_val_k = probas_val

                aps_train = average_precision_score(y_train_true, probas_train_k)
                aps_val = average_precision_score(y_val_true, probas_val_k)
                print(f"  Fold {n} (kernel={kernel_size}): train_PR-AUC={aps_train:.4f} val_PR-AUC={aps_val:.4f}")

                key = json.dumps(params_with_kernel, sort_keys=True)
                dict_val_prauc.setdefault(key, []).append(aps_val)

    dict_val_mean = {k: float(np.mean(v)) for k, v in dict_val_prauc.items()}
    dict_val_std = {k: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for k, v in dict_val_prauc.items()}
    return dict_val_mean, dict_val_std


def refit_best_model(fold_dir: str, best_params: dict, n_folds: int = 5, seed: int = SEED):
    """Refits the best hyperparameter combination on the pooled train+val data of all folds."""
    fit_params = {k: v for k, v in best_params.items() if k != "kernel_size"}

    all_train = pd.concat(
        [load_fold(fold_dir, n, "train") for n in range(1, n_folds + 1)]
        + [load_fold(fold_dir, n, "val") for n in range(1, n_folds + 1)],
        axis=0,
    ).reset_index(drop=True)

    X = all_train.iloc[:, :NUM_FEATURES]
    y = all_train.iloc[:, NUM_FEATURES]

    xgbc = XGBClassifier(
        objective="multi:softprob",
        tree_method="hist",
        eval_metric="aucpr",
        seed=seed,
        random_state=seed,
        seed_per_iteration=True,
        num_class=3,
        multi_strategy="one_output_per_tree",
        **fit_params,
    )
    xgbc.fit(X, y)
    return xgbc


def main(fold_dir: str, output_dir: str, n_folds: int = 5, seed: int = SEED):
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    dict_val_mean, dict_val_std = run_grid_search(fold_dir, n_folds=n_folds, seed=seed)

    best_key = max(dict_val_mean, key=dict_val_mean.get)
    best_params = json.loads(best_key)
    best_val_prauc = dict_val_mean[best_key]
    best_val_std = dict_val_std[best_key]

    print("\n=== Best hyperparameters ===")
    print(best_params)
    print(f"Validation PR-AUC (mean +- std over {n_folds} folds): {best_val_prauc:.4f} +- {best_val_std:.4f}")

    print("\nRefitting best model on pooled train+val data...")
    best_model = refit_best_model(fold_dir, best_params, n_folds=n_folds, seed=seed)

    model_path = os.path.join(output_dir, f"xgboost_val_prauc={best_val_prauc:.4f}.json")
    best_model.save_model(model_path)
    print(f"Saved best model to {model_path}")

    metrics_path = os.path.join(output_dir, "xgboost_best_params_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "best_params": best_params,
                "val_prauc_mean": best_val_prauc,
                "val_prauc_std": best_val_std,
                "model_path": model_path,
            },
            f,
            indent=2,
        )
    print(f"Saved metrics/params to {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Grid-search and train the XGBoost baseline model.")
    parser.add_argument("--fold-dir", default="../../data/silver/xgboost-folds")
    parser.add_argument("--output-dir", default="../../models/xgboost")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    main(args.fold_dir, args.output_dir, args.n_folds, args.seed)
