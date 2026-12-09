"""
Shared utilities for the Disability Classification project (vocal, prosody,
articulation, MFCC base learners + the meta-learner).

Disorder is treated as a single parameter (`disability`) throughout:
"learning_disability" or "speech_language_disorder" -- rather than the
notebook's separate `_ld` / `_sld` code paths.
"""
import glob
import json
import os
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
DISABILITIES = ("learning_disability", "speech_language_disorder")

# ---------------------------------------------------------------------------
# I. Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int = SEED) -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
    except ImportError:
        pass


def preprocess_audio(filepath_or_audio, sr=None, is_file=False):
    """Standard preprocessing: noise reduction + EBU loudness normalization (-23.0 LUFS)."""
    import librosa
    import noisereduce as nr
    import pyloudnorm as pyln

    if is_file:
        y, sr = librosa.load(filepath_or_audio, sr=16000)
    else:
        y, sr = filepath_or_audio, sr

    y_noise_reduced = nr.reduce_noise(y=y, sr=sr)
    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(y_noise_reduced)
    y_norm = pyln.normalize.loudness(y_noise_reduced, loudness, -23.0)
    return y_norm, sr


# ---------------------------------------------------------------------------
# III/IV/V. Canonical dataset -> KFold splits -> exploded per-file rows
# ---------------------------------------------------------------------------
def _label_disability(disabilities_str: str, disability: str) -> bool:
    """Broad ('_All') label definition used as the actual training target."""
    if disability == "learning_disability":
        return (
            "Learning Disability" in disabilities_str
            or "Difficulty Remembering, Concentrating, Paying Attention, and Understanding" in disabilities_str
            or "Difficulty Applying Knowledge" in disabilities_str
        )
    elif disability == "speech_language_disorder":
        return (
            "Speech/Language Disorder" in disabilities_str
            or "Difficulty Remembering, Concentrating, Paying Attention, and Understanding" in disabilities_str
            or "Difficulty Communicating" in disabilities_str
        )
    raise ValueError(f"Unknown disability: {disability!r}")


def prepare_folds(csv_path: str = "../../data/silver/Overall_Learner_Data.csv", seed: int = SEED, n_splits: int = 5):
    """
    Recreates the notebook's canonical 80/20 train-val/test split (stratified on a
    narrow LD/SLD/both/neither label) followed by a 5-fold Stratified K-Fold split
    of the train-val portion. Training targets use the broader "_All" label
    definition, matching the notebook.

    Returns:
        training_folds, val_folds: each a dict {"learning_disability": [(X, y) per fold],
                                                 "speech_language_disorder": [(X, y) per fold]}
        X_test: held-out test set (features)
        y_test: dict {"learning_disability": Series, "speech_language_disorder": Series}
    """
    from sklearn.model_selection import StratifiedKFold, train_test_split

    df = pd.read_csv(csv_path)
    df.dropna(inplace=True)

    for disability in DISABILITIES:
        df[disability] = df["disabilities"].apply(lambda x: _label_disability(x, disability))

    X = df.iloc[:, :12]
    # Narrow single-label target used ONLY for stratifying the outer train/val/test split
    y_narrow = df.apply(
        lambda x: 1
        if x["learning_disability"] and x["speech_language_disorder"]
        else 1
        if x["learning_disability"]
        else 2
        if x["speech_language_disorder"]
        else 0,
        axis=1,
    )

    X_trainval, X_test, y_trainval_narrow, _ = train_test_split(
        X, y_narrow, test_size=0.20, random_state=seed, stratify=y_narrow
    )

    y_trainval = {d: df.loc[X_trainval.index, d].astype(int) for d in DISABILITIES}
    y_test = {d: df.loc[X_test.index, d].astype(int) for d in DISABILITIES}

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    training_folds = {d: [] for d in DISABILITIES}
    val_folds = {d: [] for d in DISABILITIES}
    for train_index, val_index in skf.split(X_trainval, y_trainval_narrow):
        for d in DISABILITIES:
            training_folds[d].append(
                [X_trainval.iloc[train_index].copy(), y_trainval[d].iloc[train_index]]
            )
            val_folds[d].append(
                [X_trainval.iloc[val_index].copy(), y_trainval[d].iloc[val_index]]
            )

    return training_folds, val_folds, X_test, y_test


def explode_folds(X_fold: pd.DataFrame) -> pd.DataFrame:
    """Explodes a fold's per-learner rows into one row per task audio file."""
    X_fold = X_fold.copy()
    X_fold["audio_path"] = X_fold.apply(lambda x: glob.glob(x["new_path"] + "/*.wav"), axis=1)
    X_fold = X_fold.explode("audio_path")
    X_fold["task"] = X_fold["audio_path"].apply(
        lambda x: int(re.search(r"session_\d+_\d+-\d-(\d)-\d\.wav", x).group(1))
    )
    X_fold["task_id"] = X_fold["audio_path"].apply(
        lambda x: re.search(r"session_\d+_\d+-\d-(\d-\d)\.wav", x).group(1)
    )
    X_fold["task_phase"] = X_fold["audio_path"].apply(
        lambda x: re.search(r"session_\d+_\d+-\d-\d-(\d)\.wav", x).group(1)
    )
    X_fold["json_path"] = X_fold["audio_path"].apply(
        lambda x: glob.glob(str(Path(x).with_suffix(".json")))[0]
    )
    return X_fold


_ALL_TASK_IDS = {"1-0"} | {f"{m}-{n}" for m in range(2, 5) for n in range(5)}


def fill_missing_tasks(X_folds: list) -> list:
    """
    Ensures every learner (lrn_idx) has a row for every expected task_id across
    ALL folds combined, inserting NaN audio/json rows for tasks that weren't
    recorded (mirrors the notebook's `learn_missing_parts_of_folds` + `fill_no_audio`,
    scoped to the list of fold-DataFrames passed in rather than module-level globals).

    Operates on X only (no y) since the same exploded X is shared by every
    disability's y -- see `prepare_exploded_folds`.
    """
    dict_missing = {}
    for X_fold in X_folds:
        fold_groupby = X_fold.groupby(["lrn_idx"])["task_id"].agg(set)
        for lrn_idx, task_ids in fold_groupby.items():
            missing = _ALL_TASK_IDS - task_ids
            dict_missing[lrn_idx] = dict_missing.get(lrn_idx, set()).union(missing)

    filled = []
    for X_fold in X_folds:
        rows = []
        for lrn_idx in X_fold["lrn_idx"].unique():
            for missing_task in dict_missing.get(lrn_idx, set()):
                row = X_fold[X_fold["lrn_idx"] == lrn_idx].iloc[[0], :].copy()
                row["task_id"] = missing_task
                row["task"] = int(re.search(r"(\d)-\d", missing_task).group(1))
                row["task_phase"] = re.search(r"\d-(\d)", missing_task).group(1)
                row["audio_path"] = np.nan
                row["json_path"] = np.nan
                rows.append(row)
        filled.append(pd.concat([X_fold] + rows) if rows else X_fold)
    return filled


def prepare_exploded_folds(csv_path: str = "../../data/silver/Overall_Learner_Data.csv", seed: int = SEED):
    """
    Full base-learner data-prep pipeline shared by vocal/prosody/articulation/MFCC:
    canonical fold split -> explode into one row per task audio -> drop task 5
    (not used by any base learner) -> fill in missing task rows with NaN audio.

    The exploded X is identical between disabilities (same underlying fold
    split), so feature extraction downstream only needs to run ONCE per fold.
    This returns a single set of X folds plus a y lookup per disability, rather
    than duplicating the (expensive) audio feature extraction for both
    disorders as the source notebook's copy-pasted LD/SLD sections did.

    Returns:
        X_train_folds, X_val_folds: list of 5 exploded+filled DataFrames (no
            feature extraction yet -- just audio_path/json_path/task/task_phase/lrn_idx)
        y_train, y_val: dict {disability: [y per fold]}, aligned to X_*_folds[n].index
        X_test: exploded (task 5 dropped, not filled) DataFrame
        y_test: dict {disability: Series}
    """
    training_folds, val_folds, X_test, y_test = prepare_folds(csv_path=csv_path, seed=seed)

    # X is identical across disabilities for the same fold index -- use "learning_disability"
    # as the canonical source and reindex the other disability's y onto it afterwards.
    canonical_train_X = [X for X, _ in training_folds["learning_disability"]]
    canonical_val_X = [X for X, _ in val_folds["learning_disability"]]

    X_train_folds = [explode_folds(X) for X in canonical_train_X]
    X_val_folds = [explode_folds(X) for X in canonical_val_X]
    X_train_folds = [X[X["task"] != 5] for X in X_train_folds]
    X_val_folds = [X[X["task"] != 5] for X in X_val_folds]

    X_train_folds = fill_missing_tasks(X_train_folds)
    X_val_folds = fill_missing_tasks(X_val_folds)

    y_train = {
        d: [training_folds[d][n][1].loc[X_train_folds[n].index] for n in range(len(X_train_folds))]
        for d in DISABILITIES
    }
    y_val = {
        d: [val_folds[d][n][1].loc[X_val_folds[n].index] for n in range(len(X_val_folds))]
        for d in DISABILITIES
    }

    X_test_exploded = explode_folds(X_test)
    X_test_exploded = X_test_exploded[X_test_exploded["task"] != 5]

    return X_train_folds, X_val_folds, y_train, y_val, X_test_exploded, y_test


# ---------------------------------------------------------------------------
# Class weighting + model grids
# ---------------------------------------------------------------------------
def compute_weights(y, strategy: str = "balanced"):
    """Compute class weights and sample weights from labels."""
    from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

    classes = np.unique(y)
    if strategy == "balanced":
        weights = compute_class_weight("balanced", classes=classes, y=y)
    elif strategy == "sqrt":
        counts = np.bincount(y.astype(int))
        total = len(y)
        weights = np.array([np.sqrt(total / (len(classes) * c)) for c in counts])
    else:
        raise ValueError(f"Unknown strategy: {strategy!r}")

    class_weight_dict = dict(zip(classes, weights))
    sample_weights = compute_sample_weight(class_weight_dict, y)
    return class_weight_dict, sample_weights


def build_model_grid() -> dict:
    """Hyperparameter grids for the 4 candidate model families, shared across all base learners."""
    return {
        "LogisticRegression_Lasso": {
            "clf__C": [0.001, 0.01, 0.1, 1.0, 10.0],
            "clf__max_iter": [500, 1000],
        },
        "SVC": {
            "clf__C": [0.1, 1.0, 10.0],
            "clf__kernel": ["rbf", "linear"],
            "clf__gamma": ["scale", "auto"],
        },
        "RandomForest": {
            "clf__n_estimators": [100, 300],
            "clf__max_depth": [None, 5, 10],
            "clf__min_samples_split": [2, 5],
            "clf__max_features": ["sqrt", "log2"],
        },
        "XGBoost": {
            "clf__n_estimators": [100, 300],
            "clf__max_depth": [3, 6],
            "clf__learning_rate": [0.01, 0.1],
            "clf__subsample": [0.8, 1.0],
            "clf__colsample_bytree": [0.8, 1.0],
        },
    }


# ---------------------------------------------------------------------------
# Group-level (per-learner) post-processing + metrics
# ---------------------------------------------------------------------------
def group_predictions(X: pd.DataFrame, y_pred: np.ndarray, y_true, post_processing: str):
    """
    Aggregates frame/file-level predictions and ground truth up to one value per
    learner (`lrn_idx`) via mean or median, matching the notebook's Xy_pred /
    Xy_true groupby pattern used throughout every base learner's train/eval code.
    """
    Xy_pred = pd.concat(
        (X.reset_index(drop=True), pd.DataFrame(np.asarray(y_pred), columns=["y_pred"])), axis=1
    )
    Xy_true = pd.concat(
        (X.reset_index(drop=True), pd.DataFrame(np.asarray(y_true), columns=["y_true"])), axis=1
    )
    if post_processing == "mean":
        y_pred_grouped = Xy_pred.groupby(["lrn_idx"])["y_pred"].mean()
        y_true_grouped = Xy_true.groupby(["lrn_idx"])["y_true"].mean()
    elif post_processing == "median":
        y_pred_grouped = Xy_pred.groupby(["lrn_idx"])["y_pred"].median()
        y_true_grouped = Xy_true.groupby(["lrn_idx"])["y_true"].median()
    else:
        raise ValueError(f"Unknown post_processing: {post_processing!r}")
    return y_true_grouped, y_pred_grouped


def get_best_threshold_and_metrics(y_true, y_pred, beta: float = 1.0):
    """Finds the classification threshold that maximizes the F-beta score."""
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y_true, y_pred)
    fbeta_scores = (1 + beta**2) * ((precision * recall) / ((beta**2 * precision) + recall + 1e-12))
    best_idx = int(np.nanargmax(fbeta_scores[:-1]))
    return thresholds[best_idx], precision[best_idx], recall[best_idx], fbeta_scores[best_idx]


# ---------------------------------------------------------------------------
# Generic grid-search training loop
#
# Every base learner's notebook section repeated this ~120-line block 4 times
# (lasso / svm / random_forest / xgboost) with only `cols`, `training_folds`,
# and the model family changing. This single function replaces all of them.
# ---------------------------------------------------------------------------
def train_and_validate_model(
    training_folds,
    val_folds,
    model_name: str,
    exp_name: str,
    use_mlflow: bool = True,
):
    """
    Grid-searches one model family (lasso / svm / random_forest / xgboost) across
    the 5 folds x {None, mean, median} post-processing, logging every run to
    MLflow (if available) and returning every run's mean/std validation PR-AUC
    so the caller can pick the best combination.

    `training_folds` / `val_folds`: list of [X, y] per fold, where X already has
    `lrn_idx` as its first column (all downstream columns are model features).

    Returns:
        results: list of dicts, each: {"params": {...}, "val_prauc_mean": float,
                                        "val_prauc_std": float}
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import average_precision_score
    import itertools

    if use_mlflow:
        import mlflow
    grids = build_model_grid()
    results = []
    model_counter = 0

    def _iter_grid(grid_key, extra=None):
        grid = grids[grid_key]
        keys = list(grid.keys())
        combos = list(itertools.product(*[grid[k] for k in keys]))
        for combo in combos:
            params = dict(zip(keys, combo))
            if extra:
                for extra_key, extra_values in extra.items():
                    for extra_value in extra_values:
                        yield {**params, extra_key: extra_value}
            else:
                yield params

    strategies = ["balanced", "sqrt"]
    post_processings = [None, "mean", "median"]

    def _build_model(model_name, params, class_weight_dict, scale_pos_weight, seed=SEED):
        if model_name == "lasso":
            return Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            penalty="l1",
                            solver="saga",
                            class_weight=class_weight_dict,
                            max_iter=params["clf__max_iter"],
                            C=params["clf__C"],
                            random_state=seed,
                        ),
                    ),
                ]
            )
        elif model_name == "svm":
            return Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        SVC(
                            class_weight=class_weight_dict,
                            probability=True,
                            kernel=params["clf__kernel"],
                            C=params["clf__C"],
                            gamma=params["clf__gamma"],
                            random_state=seed,
                        ),
                    ),
                ]
            )
        elif model_name == "random_forest":
            return Pipeline(
                [
                    (
                        "clf",
                        RandomForestClassifier(
                            class_weight=class_weight_dict,
                            n_estimators=params["clf__n_estimators"],
                            max_depth=params["clf__max_depth"],
                            min_samples_split=params["clf__min_samples_split"],
                            max_features=params["clf__max_features"],
                            random_state=seed,
                            n_jobs=-1,
                        ),
                    )
                ]
            )
        elif model_name == "xgboost":
            return Pipeline(
                [
                    (
                        "clf",
                        XGBClassifier(
                            objective="reg:logistic",
                            random_state=seed,
                            n_jobs=-1,
                            n_estimators=params["clf__n_estimators"],
                            max_depth=params["clf__max_depth"],
                            learning_rate=params["clf__learning_rate"],
                            subsample=params["clf__subsample"],
                            colsample_bytree=params["clf__colsample_bytree"],
                            scale_pos_weight=scale_pos_weight,
                        ),
                    )
                ]
            )
        raise ValueError(f"Unknown model_name: {model_name!r}")

    grid_key = {
        "lasso": "LogisticRegression_Lasso",
        "svm": "SVC",
        "random_forest": "RandomForest",
        "xgboost": "XGBoost",
    }[model_name]

    param_iterable = list(_iter_grid(grid_key))
    strategy_list = strategies if model_name != "xgboost" else [None]

    for strategy in strategy_list:
        for base_params in param_iterable:
            for post_processing in post_processings:
                run_name = f"{exp_name}_{model_counter + 1}"
                run_ctx = mlflow.start_run(run_name=run_name) if use_mlflow else _NullContext()
                with run_ctx:
                    params = {
                        "model": model_name,
                        "weight_strategy": strategy,
                        "post_processing": post_processing,
                        **base_params,
                    }
                    train_praucs, val_praucs = [], []
                    dict_models = {}
                    for n, (train_fold, val_fold) in enumerate(zip(training_folds, val_folds)):
                        X_train, y_train = train_fold
                        X_val, y_val = val_fold

                        if model_name == "xgboost":
                            classes, counts = np.unique(y_train, return_counts=True)
                            scale_pos_weight = (counts[0] / counts[1]) if len(classes) == 2 else None
                            class_weight_dict = None
                        else:
                            class_weight_dict, _ = compute_weights(y_train, strategy=strategy)
                            scale_pos_weight = None

                        model = _build_model(model_name, params, class_weight_dict, scale_pos_weight)
                        model.fit(X_train.iloc[:, 1:], y_train)

                        y_pred_train = model.predict_proba(X_train.iloc[:, 1:])[:, 1]
                        y_pred_val = model.predict_proba(X_val.iloc[:, 1:])[:, 1]

                        if post_processing:
                            y_true_train_g, y_pred_train_g = group_predictions(
                                X_train, y_pred_train, y_train, post_processing
                            )
                            y_true_val_g, y_pred_val_g = group_predictions(
                                X_val, y_pred_val, y_val, post_processing
                            )
                            train_prauc = average_precision_score(y_true_train_g, y_pred_train_g)
                            val_prauc = average_precision_score(y_true_val_g, y_pred_val_g)
                        else:
                            train_prauc = average_precision_score(y_train, y_pred_train)
                            val_prauc = average_precision_score(y_val, y_pred_val)

                        train_praucs.append(train_prauc)
                        val_praucs.append(val_prauc)
                        if use_mlflow:
                            mlflow.log_metric("training_prauc", train_prauc)
                            mlflow.log_metric("validation_prauc", val_prauc)

                    if use_mlflow:
                        mlflow.log_params(params)
                        mlflow.log_metric("mean_training_prauc", float(np.mean(train_praucs)))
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
                    model_counter += 1

    return results


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def fit_final_model(model_name: str, params: dict, X: pd.DataFrame, y, seed: int = SEED):
    """Builds and fits a single model of the given family + params on the given (pooled) data."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    strategy = params.get("weight_strategy")
    if model_name == "xgboost":
        classes, counts = np.unique(y, return_counts=True)
        scale_pos_weight = (counts[0] / counts[1]) if len(classes) == 2 else None
        model = Pipeline(
            [
                (
                    "clf",
                    XGBClassifier(
                        objective="reg:logistic",
                        random_state=seed,
                        n_jobs=-1,
                        n_estimators=params["clf__n_estimators"],
                        max_depth=params["clf__max_depth"],
                        learning_rate=params["clf__learning_rate"],
                        subsample=params["clf__subsample"],
                        colsample_bytree=params["clf__colsample_bytree"],
                        scale_pos_weight=scale_pos_weight,
                    ),
                )
            ]
        )
    else:
        class_weight_dict, _ = compute_weights(y, strategy=strategy)
        if model_name == "lasso":
            model = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            penalty="l1",
                            solver="saga",
                            class_weight=class_weight_dict,
                            max_iter=params["clf__max_iter"],
                            C=params["clf__C"],
                            random_state=seed,
                        ),
                    ),
                ]
            )
        elif model_name == "svm":
            model = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        SVC(
                            class_weight=class_weight_dict,
                            probability=True,
                            kernel=params["clf__kernel"],
                            C=params["clf__C"],
                            gamma=params["clf__gamma"],
                            random_state=seed,
                        ),
                    ),
                ]
            )
        elif model_name == "random_forest":
            model = Pipeline(
                [
                    (
                        "clf",
                        RandomForestClassifier(
                            class_weight=class_weight_dict,
                            n_estimators=params["clf__n_estimators"],
                            max_depth=params["clf__max_depth"],
                            min_samples_split=params["clf__min_samples_split"],
                            max_features=params["clf__max_features"],
                            random_state=seed,
                            n_jobs=-1,
                        ),
                    )
                ]
            )
        else:
            raise ValueError(f"Unknown model_name: {model_name!r}")

    model.fit(X.iloc[:, 1:], y)
    return model
