"""
Generic "Analysis Expert" wrapper, used by the meta-learner to train/serve each
base learner (vocal, prosody, articulation, MFCC) with a uniform interface.
"""
from copy import deepcopy

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from utils import compute_weights, SEED


def _vocal_estimator(disability, params, class_weight_dict, scale_pos_weight, seed):
    if disability == "learning_disability":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(class_weight=class_weight_dict, probability=True, random_state=seed, **params)),
            ]
        )
    return Pipeline(
        [("clf", XGBClassifier(objective="reg:logistic", random_state=seed, n_jobs=-1,
                                scale_pos_weight=scale_pos_weight, **params))]
    )


def _prosody_estimator(disability, params, class_weight_dict, scale_pos_weight, seed):
    return Pipeline(
        [("clf", XGBClassifier(objective="reg:logistic", random_state=seed, n_jobs=-1,
                                scale_pos_weight=scale_pos_weight, **params))]
    )


def _articulation_estimator(disability, params, class_weight_dict, scale_pos_weight, seed):
    if disability == "learning_disability":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(penalty="l1", solver="saga", class_weight=class_weight_dict,
                                            random_state=seed, **params)),
            ]
        )
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", SVC(class_weight=class_weight_dict, probability=True, random_state=seed, **params)),
        ]
    )


def _mfcc_estimator(disability, params, class_weight_dict, scale_pos_weight, seed):
    return Pipeline(
        [("clf", RandomForestClassifier(class_weight=class_weight_dict, random_state=seed, n_jobs=-1, **params))]
    )


# Per-feature-set: (`cols`, estimator builder, default best hyperparameters per disability)
# Default hyperparameters below are the best configurations found via each base
# learner's own train.py grid search in the source notebook.
FEATURE_REGISTRY = {
    "vocal": {
        "cols": ["lrn_idx", "local_jitter", "local_shimmer", "hnr_mean", "hnr_std",
                 "task_1", "task_2", "task_3", "task_4", "part_1", "part_2", "part_3", "part_4", "part_5"],
        "estimator_builder": _vocal_estimator,
        "default_params": {
            "learning_disability": {"strategy": "balanced", "C": 0.1, "gamma": "auto",
                                     "kernel": "rbf", "post_processing": "median"},
            "speech_language_disorder": {"max_depth": 6, "learning_rate": 0.01, "n_estimators": 100,
                                          "subsample": 0.8, "colsample_bytree": 1.0, "post_processing": "mean"},
        },
    },
    "prosody": {
        "cols": ["lrn_idx", "pauses", "lag_time", "total_excursion", "range_hz", "f0_mean", "f0_median",
                 "amp_std", "intensity_std", "loudness", "total_duration", "true_spk_duration", "spk_rate",
                 "total_speech_to_silence_ratio", "task_1", "task_2", "task_3", "task_4",
                 "part_1", "part_2", "part_3", "part_4", "part_5"],
        "estimator_builder": _prosody_estimator,
        "default_params": {
            "learning_disability": {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.01, "subsample": 0.8,
                                     "colsample_bytree": 1.0, "post_processing": "median"},
            "speech_language_disorder": {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.1, "subsample": 1.0,
                                          "colsample_bytree": 0.8, "post_processing": "mean"},
        },
    },
    "articulation": {
        "cols": ["lrn_idx", "f1_mean", "f1_std", "f2_mean", "f2_std", "perim_chull_bark", "area_chull_bark",
                 "lev_dist", "task_1", "task_2", "task_3", "task_4", "part_1", "part_2", "part_3", "part_4", "part_5"],
        "estimator_builder": _articulation_estimator,
        "default_params": {
            "learning_disability": {"C": 0.1, "max_iter": 1000, "post_processing": "mean", "strategy": "sqrt"},
            "speech_language_disorder": {"strategy": "sqrt", "C": 0.1, "gamma": "auto", "kernel": "rbf",
                                          "post_processing": "mean"},
        },
    },
    "mfcc": {
        "cols": ["lrn_idx"] + [str(i) for i in range(78)] +
                ["task_1", "task_2", "task_3", "task_4", "part_1", "part_2", "part_3", "part_4", "part_5"],
        "estimator_builder": _mfcc_estimator,
        "default_params": {
            "learning_disability": {"n_estimators": 100, "max_depth": 5, "min_samples_split": 5,
                                     "max_features": "sqrt", "strategy": "balanced", "post_processing": "mean"},
            "speech_language_disorder": {"n_estimators": 300, "max_depth": None, "min_samples_split": 2,
                                          "max_features": "sqrt", "strategy": "sqrt", "post_processing": "mean"},
        },
    },
}


class Expert:
    """
    Generic per-feature-set base learner used by the meta-learner: trains a
    model, produces (optionally learner-level-aggregated) probabilities, and
    supports a post-hoc calibration layer (a no-penalty Logistic Regression
    fit on the raw probability -> label mapping), mirroring the notebook's
    Vocal/Prosody/Articulation/Spectrogram Expert classes.
    """

    def __init__(self, feature_set: str, disability: str, dict_params: dict = None, seed: int = SEED):
        if feature_set not in FEATURE_REGISTRY:
            raise ValueError(f"Unknown feature_set: {feature_set!r}")
        self.feature_set = feature_set
        self.disability = disability
        self.trained = False
        self.calibrated = False
        self.seed = seed

        registry = FEATURE_REGISTRY[feature_set]
        self.cols = registry["cols"]
        self._estimator_builder = registry["estimator_builder"]

        params = deepcopy(dict_params) if dict_params is not None else deepcopy(registry["default_params"][disability])
        self.post_processing = params.pop("post_processing", None)
        self.weight_strategy = params.pop("strategy", None)
        self.dict_params = params

    def initialize_model(self, training_y: pd.Series):
        self.class_weight_dict = None
        try:
            self.class_weight_dict, _ = compute_weights(training_y, strategy=self.weight_strategy)
        except Exception:
            pass
        classes, counts = np.unique(training_y, return_counts=True)
        self.scale_pos_weight = (counts[0] / counts[1]) if len(classes) == 2 else None
        self.model = self._estimator_builder(
            self.disability, self.dict_params, self.class_weight_dict, self.scale_pos_weight, self.seed
        )

    def train(self, training_X: pd.DataFrame, training_y: pd.Series):
        training_X = training_X[self.cols]
        self.model.fit(training_X.iloc[:, 1:], training_y)
        self.trained = True

    def _aggregate(self, input_X: pd.DataFrame, y_pred: np.ndarray):
        if not self.post_processing:
            return y_pred
        Xy_pred = pd.concat(
            (input_X.reset_index(drop=True), pd.DataFrame(y_pred, columns=["y_pred"])), axis=1
        )
        if self.post_processing == "mean":
            return Xy_pred.groupby(["lrn_idx"])["y_pred"].mean()
        elif self.post_processing == "median":
            return Xy_pred.groupby(["lrn_idx"])["y_pred"].median()
        raise ValueError(f"Unknown post_processing: {self.post_processing!r}")

    def predict_proba(self, input_X: pd.DataFrame):
        if not self.trained:
            raise RuntimeError("Model is not yet fitted.")
        y_pred = self.model.predict_proba(input_X[self.cols].iloc[:, 1:])[:, 1]
        if self.calibrated:
            y_pred = self.calibrator.predict_proba(y_pred.reshape(-1, 1))[:, 1]
        return self._aggregate(input_X, y_pred)

    def calibrate(self, input_X: pd.DataFrame = None, input_y: pd.Series = None,
                  y_pred_custom: np.ndarray = None, custom_fit: bool = False):
        self.calibrator = LogisticRegression(
            penalty=None, random_state=self.seed, solver="saga", n_jobs=-1, max_iter=5000
        )
        if custom_fit:
            self.calibrator.fit(y_pred_custom.reshape(-1, 1), input_y)
        else:
            y_pred = self.model.predict_proba(input_X[self.cols].iloc[:, 1:])[:, 1]
            self.calibrator.fit(y_pred.reshape(-1, 1), input_y)
        self.calibrated = True

    def group_gt(self, input_X: pd.DataFrame, input_y: pd.Series):
        y_true_df = pd.Series(np.asarray(input_y), name="y_true")
        Xy_true = pd.concat((input_X.reset_index(drop=True), y_true_df), axis=1)
        return Xy_true.groupby(["lrn_idx"])["y_true"].mean()
