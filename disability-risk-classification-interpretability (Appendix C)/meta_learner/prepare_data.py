"""
Prepare Data - Meta-learner (Congregation of Experts)

Builds the meta-learner's training data: out-of-fold (OOF) per-learner
probabilities from each of the 4 base experts (vocal, prosody, articulation,
MFCC), stacked into one feature row per learner (`vocal_proba`,
`prosody_proba`, `articulation_proba`, `mfcc_proba`).

For each of the 5 outer folds, each base expert is trained fresh on that
fold's training split (using the feature-set's default best hyperparameters
from `common/expert.py`, or overrides from `--params-json`) and used to
predict on that fold's *validation* split only -- so every learner's
meta-features come from a model that never saw them during training (leak-free
stacking), mirroring the notebook's "LeaveOneOut Strategy End-to-End" section.

The meta-learner's own 5-fold split reuses the SAME outer fold membership as
the base learners (meta-train fold n = OOF rows for learners in the base
learners' outer training_fold n; meta-val fold n = OOF rows for learners in
outer val_fold n), so no additional splitting/leakage is introduced.

IMPORTANT -- the 5 fold-specific Experts trained here are also SAVED to disk
(under `<output-dir>/experts/<disability>/<feature_set>/`), along with a
per-fold weight (that fold's validation PR-AUC, squared and normalized across
the 5 folds -- mirroring the notebook's `dict_weights` pattern). This matters:
`eval.py` and `infer.py` reuse this exact saved 5-fold weighted ensemble
rather than a separately-trained pooled model, so the base-expert
probabilities the meta-learner sees at evaluation/inference time come from
the SAME kind of model (fold-wise, never-seen-this-learner) that its weights
were fit against during training here. Using a differently-trained pooled
model at eval/inference time would create a distribution mismatch between
what the meta-learner was calibrated on and what it actually receives.

Requires each base learner's `prepare_data.py` to have already been run
(reads their `train_folds.pkl` / `val_folds.pkl`).

Usage:
    python prepare_data.py --vocal-fold-dir ../../data/silver/vocal-folds \
                            --prosody-fold-dir ../../data/silver/prosody-folds \
                            --articulation-fold-dir ../../data/silver/articulation-folds \
                            --mfcc-fold-dir ../../data/silver/mfcc-folds \
                            --output-dir ../../data/silver/meta-learner-folds
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import set_seed, SEED, DISABILITIES  # noqa: E402
from expert import Expert  # noqa: E402

FEATURE_SETS = ["vocal", "prosody", "articulation", "mfcc"]
PROBA_COLS = [f"{fs}_proba" for fs in FEATURE_SETS]


def load_base_folds(fold_dirs: dict):
    """Loads each base learner's train_folds.pkl / val_folds.pkl."""
    data = {}
    for feature_set, fold_dir in fold_dirs.items():
        with open(os.path.join(fold_dir, "train_folds.pkl"), "rb") as f:
            train_data = pickle.load(f)
        with open(os.path.join(fold_dir, "val_folds.pkl"), "rb") as f:
            val_data = pickle.load(f)
        data[feature_set] = {"train": train_data, "val": val_data}
    return data


def build_oof_probabilities_and_experts(data: dict, disability: str, params_overrides: dict = None):
    """
    Trains each base expert per outer fold and predicts (per-learner-aggregated)
    probabilities on that fold's validation split.

    Returns:
        oof_df: DataFrame [lrn_idx, vocal_proba, ..., label, fold], one row per
            learner across the whole train-val pool.
        fold_experts: dict {feature_set: [Expert_fold1, ..., Expert_fold5]} --
            the actual trained experts, to be saved and reused by eval.py/infer.py.
        fold_weights: dict {feature_set: [weight_fold1, ..., weight_fold5]} --
            each fold's held-out validation PR-AUC, squared and normalized to
            sum to 1 across the 5 folds (mirrors the notebook's `dict_weights`).
    """
    params_overrides = params_overrides or {}
    n_folds = len(data[FEATURE_SETS[0]]["train"]["X"])
    fold_tables = []
    fold_experts = {fs: [] for fs in FEATURE_SETS}
    fold_perf = {fs: [] for fs in FEATURE_SETS}

    for n in range(n_folds):
        print(f"  Fold {n + 1}/{n_folds}")
        proba_series = {}
        y_true_series = None

        for feature_set in FEATURE_SETS:
            X_train = data[feature_set]["train"]["X"][n]
            y_train = data[feature_set]["train"]["y"][disability][n]
            X_val = data[feature_set]["val"]["X"][n]
            y_val = data[feature_set]["val"]["y"][disability][n]

            params = params_overrides.get(feature_set, {}).get(disability)
            expert = Expert(feature_set=feature_set, disability=disability, dict_params=params)
            if not expert.post_processing:
                raise ValueError(
                    f"{feature_set}/{disability} has no post_processing configured -- per-fold weighting "
                    "requires per-learner-aggregated probabilities to score each fold's validation PR-AUC."
                )
            expert.initialize_model(y_train)
            expert.train(X_train, y_train)

            proba = expert.predict_proba(X_val)
            y_true = expert.group_gt(X_val, y_val)

            fold_experts[feature_set].append(expert)
            fold_perf[feature_set].append(average_precision_score(y_true, proba))

            proba_series[feature_set] = proba
            if y_true_series is None:
                y_true_series = y_true

        fold_df = pd.DataFrame({f"{fs}_proba": proba_series[fs] for fs in FEATURE_SETS})
        fold_df["label"] = y_true_series
        # Feature sets can disagree on which learners they cover (e.g. articulation
        # only uses tasks 3/4) -- drop any learner missing a base-expert probability
        # rather than silently training the meta-learner on NaNs.
        n_before = len(fold_df)
        fold_df = fold_df.dropna()
        if len(fold_df) < n_before:
            print(f"    Dropped {n_before - len(fold_df)} learner(s) missing one or more base-expert probabilities")
        fold_df = fold_df.reset_index().rename(columns={"index": "lrn_idx"})
        fold_df["fold"] = n
        fold_tables.append(fold_df)

    fold_weights = {}
    for feature_set in FEATURE_SETS:
        perf_sq = np.array(fold_perf[feature_set]) ** 2
        fold_weights[feature_set] = (perf_sq / perf_sq.sum()).tolist()
        print(f"  {feature_set} per-fold val PR-AUC: {[round(p, 4) for p in fold_perf[feature_set]]}"
              f" -> weights: {[round(w, 4) for w in fold_weights[feature_set]]}")

    oof_df = pd.concat(fold_tables, axis=0).reset_index(drop=True)
    return oof_df, fold_experts, fold_weights


def save_fold_experts(fold_experts: dict, fold_weights: dict, output_dir: str, disability: str):
    """Saves each feature-set's 5 fold-experts + their weights, for eval.py/infer.py to reuse verbatim."""
    for feature_set in FEATURE_SETS:
        feature_dir = os.path.join(output_dir, "experts", disability, feature_set)
        os.makedirs(feature_dir, exist_ok=True)

        for n, expert in enumerate(fold_experts[feature_set], start=1):
            with open(os.path.join(feature_dir, f"fold_{n}_expert.pkl"), "wb") as f:
                pickle.dump(expert, f)

        with open(os.path.join(feature_dir, "weights.json"), "w") as f:
            json.dump({"weights": fold_weights[feature_set]}, f, indent=2)

    print(f"Saved {len(FEATURE_SETS)} feature-sets' fold-expert ensembles for {disability} to {output_dir}/experts/")


def split_meta_folds(oof_df: pd.DataFrame, data: dict):
    """
    Rebuilds the meta-learner's 5 folds using the SAME outer fold membership as
    the base learners: meta-val fold n = OOF rows for learners whose original
    outer fold assignment was `n` (`oof_df["fold"] == n`); meta-train fold n =
    every other row.
    """
    n_folds = oof_df["fold"].nunique()
    training_folds, val_folds = [], []
    for n in range(n_folds):
        val_df = oof_df[oof_df["fold"] == n].drop(columns=["fold"]).drop_duplicates(subset=["lrn_idx"])
        train_df = oof_df[oof_df["fold"] != n].drop(columns=["fold"]).drop_duplicates(subset=["lrn_idx"])

        X_train = train_df[["lrn_idx"] + PROBA_COLS].reset_index(drop=True)
        y_train = train_df["label"].reset_index(drop=True)
        X_val = val_df[["lrn_idx"] + PROBA_COLS].reset_index(drop=True)
        y_val = val_df["label"].reset_index(drop=True)

        training_folds.append([X_train, y_train])
        val_folds.append([X_val, y_val])
    return training_folds, val_folds


def main(fold_dirs: dict, output_dir: str, params_json: str, seed: int = SEED):
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    params_overrides = {}
    if params_json and os.path.exists(params_json):
        with open(params_json, "r") as f:
            params_overrides = json.load(f)

    print("Loading base-learner folds...")
    data = load_base_folds(fold_dirs)

    for disability in DISABILITIES:
        print(f"\n=== Building OOF meta-features for {disability} ===")
        oof_df, fold_experts, fold_weights = build_oof_probabilities_and_experts(data, disability, params_overrides)
        training_folds, val_folds = split_meta_folds(oof_df, data)

        with open(os.path.join(output_dir, f"{disability}_train_folds.pkl"), "wb") as f:
            pickle.dump(training_folds, f)
        with open(os.path.join(output_dir, f"{disability}_val_folds.pkl"), "wb") as f:
            pickle.dump(val_folds, f)
        with open(os.path.join(output_dir, f"{disability}_oof_full.pkl"), "wb") as f:
            pickle.dump(oof_df, f)
        print(f"Saved meta-learner folds for {disability} to {output_dir}")

        save_fold_experts(fold_experts, fold_weights, output_dir, disability)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build OOF base-expert probability features for the meta-learner.")
    parser.add_argument("--vocal-fold-dir", default="../../data/silver/vocal-folds")
    parser.add_argument("--prosody-fold-dir", default="../../data/silver/prosody-folds")
    parser.add_argument("--articulation-fold-dir", default="../../data/silver/articulation-folds")
    parser.add_argument("--mfcc-fold-dir", default="../../data/silver/mfcc-folds")
    parser.add_argument("--output-dir", default="../../data/silver/meta-learner-folds")
    parser.add_argument(
        "--params-json", default=None,
        help="Optional JSON overriding common/expert.py's default per-feature/disorder hyperparameters, "
             "shaped like {feature_set: {disorder: {param: value, ...}}}",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    fold_dirs = {
        "vocal": args.vocal_fold_dir,
        "prosody": args.prosody_fold_dir,
        "articulation": args.articulation_fold_dir,
        "mfcc": args.mfcc_fold_dir,
    }
    main(fold_dirs, args.output_dir, args.params_json, args.seed)
