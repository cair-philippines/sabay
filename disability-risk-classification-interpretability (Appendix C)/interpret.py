"""
Interpretability - SHAP explanations for the base "Analysis Expert" models

Extracted and generalized from `011_Disability_CLS_Interpretation_Linux_v2.ipynb`.

Two modes:

  shap          Explains one base feature-set's (vocal/prosody/articulation/mfcc)
                prediction for one learner's recordings, using that feature-set's
                saved 5-fold weighted expert ensemble (from
                `meta_learner/prepare_data.py`) -- the SAME ensemble that
                `meta_learner/eval.py`/`infer.py` use -- rather than a
                separately-trained pooled model. For each fold: builds a SHAP
                explainer against a background sample of THAT FOLD's own
                training data (mirroring the notebook's per-fold explainers),
                computes per-file SHAP values, aggregates them across the
                learner's files (mean/median, matching that fold expert's own
                post-processing setting), and weights the result by that
                fold's validation-performance weight. The 5 folds' weighted
                attributions are summed, mirroring how their probabilities are
                combined -- so the explanation actually matches the
                probability being explained.

  convex-hull   Plots a learner's Bark-scale vowel-space convex hull (the
                articulation expert's `perim_chull_bark` / `area_chull_bark`
                features) -- the notebook's "V. Convex Hull Vertices" section.
                (Independent of any model/ensemble -- computed directly from
                the learner's own formant recordings.)

Explainer selection is auto-detected from each fold's fitted model rather
than hardcoded, since this project's `train.py` scripts grid-search across 4
model families (lasso/svm/random_forest/xgboost) and the winning family can
differ per feature-set/disorder/fold:
  - LogisticRegression -> shap.LinearExplainer (exact, fast) on scaled inputs
  - RandomForest / XGBoost -> shap.TreeExplainer (exact, fast)
  - anything else (SVC, ...) -> generic shap.Explainer(model.predict_proba, background)
    (SHAP falls back to a model-agnostic Permutation/Kernel explainer)

Usage:
    # SHAP explanation for one learner, one feature-set, one disorder
    python interpret.py shap --feature-set vocal --disorder learning_disability \
        --experts-dir ../data/silver/meta-learner-folds/experts \
        --fold-dir ../data/silver/vocal-folds \
        --learner-dir /path/to/learner_session_folder \
        --output-dir ../reports/vocal_ld_explanation

    # Articulation vowel-space convex hull plot
    python interpret.py convex-hull --learner-dir /path/to/learner_session_folder \
        --output-dir ../reports/vowel_space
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

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(PROJECT_ROOT, "common"))
from utils import DISABILITIES  # noqa: E402

FEATURE_SETS = ["vocal", "prosody", "articulation", "mfcc"]
_FEATURE_DIRS = {"vocal": "vocal", "prosody": "prosody", "articulation": "articulation", "mfcc": "MFCC"}
N_TRAILING_ONEHOT_COLS = 9  # every base learner appends task_1..task_4 + part_1..part_5 last
BACKGROUND_SAMPLE_SIZE = 150
SEED = 42

_MODULES = {}


# ---------------------------------------------------------------------------
# Loading each base learner's own feature-extraction code without collisions
# (every feature-set directory has an identically-named flat prepare_data.py)
# ---------------------------------------------------------------------------
def _load_prepare_data_module(feature_set: str):
    module_name = f"_{feature_set}_prepare_data"
    path = os.path.join(PROJECT_ROOT, _FEATURE_DIRS[feature_set], "prepare_data.py")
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


# ---------------------------------------------------------------------------
# Feature extraction for one learner's raw audio (mirrors meta_learner/infer.py)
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
    """Extracts one row per task recording for a learner, using that feature-set's own extraction functions."""
    module = _get_module(feature_set)

    if feature_set == "vocal":
        entries = collect_learner_files(learner_dir)
        rows = [module.get_vocal_features(a, j, t, p) for a, j, t, p, _ in entries]
        return pd.DataFrame(rows, columns=module.FEATURE_COLS)

    if feature_set == "prosody":
        entries = collect_learner_files(learner_dir)
        rows = [module.get_prosody_features(a, j, t, p) for a, j, t, p, _ in entries]
        return pd.DataFrame(rows, columns=module.FEATURE_COLS)

    if feature_set == "mfcc":
        entries = collect_learner_files(learner_dir)
        rows = [module.get_mfccs_features(a, j, t, p) for a, j, t, p, _ in entries]
        return pd.DataFrame(rows, columns=module.FEATURE_COLS)

    if feature_set == "articulation":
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

        return pd.DataFrame(rows, columns=module.FEATURE_COLS)

    raise ValueError(f"Unknown feature_set: {feature_set!r}")


def load_fold_background_sample(fold_dir: str, fold_index: int, cols: list,
                                 sample_size: int = BACKGROUND_SAMPLE_SIZE, seed: int = SEED):
    """
    A random sample of ONE fold's own training data, used as that fold's SHAP
    background distribution -- matching the notebook's per-fold explainers
    (each fold's expert only ever saw that fold's own training split, so its
    SHAP baseline should reflect that same distribution, not the pooled data).
    """
    with open(os.path.join(fold_dir, "train_folds.pkl"), "rb") as f:
        data = pickle.load(f)
    X_fold = data["X"][fold_index][cols].iloc[:, 1:]  # drop lrn_idx
    if len(X_fold) > sample_size:
        X_fold = X_fold.sample(n=sample_size, random_state=seed)
    return X_fold.reset_index(drop=True)


# ---------------------------------------------------------------------------
# SHAP explainer selection + attribution computation
# ---------------------------------------------------------------------------
def build_explainer(model, background: pd.DataFrame):
    """
    Picks the most appropriate SHAP explainer for the fitted pipeline's final
    estimator. Returns (explainer, kind) where kind in {"linear", "tree", "generic"}
    tells the caller how to feed inputs and interpret the output shape.
    """
    import shap
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier

    tree_types = [RandomForestClassifier]
    try:
        from xgboost import XGBClassifier

        tree_types.append(XGBClassifier)
    except ImportError:
        pass

    final_estimator = model.named_steps["clf"] if hasattr(model, "named_steps") else model
    scaler = model.named_steps.get("scaler") if hasattr(model, "named_steps") else None

    if isinstance(final_estimator, LogisticRegression):
        background_input = scaler.transform(background) if scaler is not None else background.values
        explainer = shap.LinearExplainer(final_estimator, background_input)
        return explainer, "linear"

    if isinstance(final_estimator, tuple(tree_types)):
        explainer = shap.TreeExplainer(final_estimator)
        return explainer, "tree"

    explainer = shap.Explainer(model.predict_proba, background)
    return explainer, "generic"


def compute_shap_attribution(model, background: pd.DataFrame, features_df: pd.DataFrame, post_processing: str):
    """
    Computes per-file SHAP values, aggregates across a learner's files (mean or
    median, matching the model's own post-processing setting), and drops the
    trailing task/phase one-hot columns.

    Returns (attribution: np.ndarray, feature_names: list[str])
    """
    explainer, kind = build_explainer(model, background)
    feature_names = list(features_df.columns[:-N_TRAILING_ONEHOT_COLS])
    scaler = model.named_steps.get("scaler") if hasattr(model, "named_steps") else None

    if kind in ("linear", "tree"):
        X_input = scaler.transform(features_df) if scaler is not None else features_df.values
        shap_values = explainer(X_input)
    else:
        shap_values = explainer(features_df)

    values = shap_values.values
    if values.ndim == 3:
        values = values[:, :, 1]  # positive ("at risk") class

    values = values[:, :-N_TRAILING_ONEHOT_COLS]
    agg = np.median(values, axis=0) if post_processing == "median" else np.mean(values, axis=0)
    return agg, feature_names


def plot_attribution(feature_names: list, attribution: np.ndarray, title: str, save_path: str = None):
    import matplotlib.pyplot as plt

    order = np.argsort(np.abs(attribution))[::-1]
    names_sorted = [feature_names[i] for i in order]
    values_sorted = attribution[order]
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in values_sorted]

    fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(names_sorted))))
    ax.barh(names_sorted[::-1], values_sorted[::-1], color=colors[::-1])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP value (impact on risk probability)")
    ax.set_title(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved plot to {save_path}")
    plt.close(fig)


def _load_transcripts(args):
    transcripts_json = getattr(args, "transcripts_json", None)
    if transcripts_json and os.path.exists(transcripts_json):
        with open(transcripts_json, "r") as f:
            return json.load(f)
    return None


def run_shap(args):
    experts, weights = load_fold_ensemble(args.experts_dir, args.disorder, args.feature_set)
    cols = experts[0].cols
    features_df = extract_features_for_learner(args.feature_set, args.learner_dir, transcripts=_load_transcripts(args))

    total_attribution = None
    feature_names = None
    for n, (expert, weight) in enumerate(zip(experts, weights)):
        fold_background = load_fold_background_sample(args.fold_dir, n, cols, seed=args.seed)
        post_processing = args.post_processing or expert.post_processing

        attribution, feature_names = compute_shap_attribution(expert.model, fold_background, features_df, post_processing)
        weighted = attribution * weight
        total_attribution = weighted if total_attribution is None else total_attribution + weighted

    print(f"=== SHAP explanation: {args.feature_set} / {args.disorder} (5-fold weighted ensemble) ===")
    print(f"Learner: {args.learner_dir}")
    ranked = sorted(zip(feature_names, total_attribution), key=lambda x: abs(x[1]), reverse=True)
    for name, value in ranked:
        direction = "increases" if value > 0 else "decreases"
        print(f"  {name:>24s}: {value:+.5f}  ({direction} risk)")

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        pkl_path = os.path.join(args.output_dir, f"{args.disorder}_{args.feature_set}_shap.pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump({"feature_names": feature_names, "attribution": total_attribution}, f)
        print(f"Saved raw SHAP attribution to {pkl_path}")

        plot_path = os.path.join(args.output_dir, f"{args.disorder}_{args.feature_set}_shap.png")
        plot_attribution(feature_names, total_attribution, title=f"{args.feature_set} - {args.disorder}", save_path=plot_path)


# ---------------------------------------------------------------------------
# Convex hull vertices (articulation vowel space) -- notebook section V
# ---------------------------------------------------------------------------
def run_convex_hull(args):
    from scipy.spatial import ConvexHull

    module = _get_module("articulation")
    entries = collect_learner_files(args.learner_dir, tasks_allowed=(3, 4))
    bark_points = [module.get_both_bark_formant_1_and_2(a, j) for a, j, t, p, _ in entries]
    bark_points = [pt for pt in bark_points if isinstance(pt, tuple)]
    if len(bark_points) < 3:
        raise ValueError(
            f"Only {len(bark_points)} usable (F1, F2) points found in {args.learner_dir} -- "
            "need at least 3 to compute a convex hull."
        )

    points = np.array(bark_points)
    hull = ConvexHull(points)

    print(f"=== Vowel-space convex hull: {args.learner_dir} ===")
    print(f"Perimeter (Bark): {hull.area:.4f}")
    print(f"Area (Bark^2): {hull.volume:.4f}")

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "hull.pkl"), "wb") as f:
            pickle.dump(hull, f)

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot(points[:, 0], points[:, 1], "o")
        for simplex in hull.simplices:
            ax.plot(points[simplex, 0], points[simplex, 1], "k-")
        ax.plot(points[hull.vertices, 0], points[hull.vertices, 1], "r--", lw=2)
        ax.plot(points[hull.vertices[0], 0], points[hull.vertices[0], 1], "ro")
        ax.set_xlabel("F1 (Bark)")
        ax.set_ylabel("F2 (Bark)")
        ax.set_title("Vowel-space convex hull")
        fig.tight_layout()
        plot_path = os.path.join(args.output_dir, "hull.png")
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"Saved hull + plot to {args.output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Interpretability tools for the disability-classification base learners.")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    shap_parser = subparsers.add_parser("shap", help="SHAP feature-attribution explanation for one learner.")
    shap_parser.add_argument("--feature-set", required=True, choices=FEATURE_SETS)
    shap_parser.add_argument("--disorder", required=True, choices=DISABILITIES)
    shap_parser.add_argument("--experts-dir", required=True,
                              help="The 'experts' directory produced by meta_learner/prepare_data.py "
                                   "(contains <disability>/<feature_set>/fold_N_expert.pkl + weights.json)")
    shap_parser.add_argument("--fold-dir", required=True,
                              help="<feature>/prepare_data.py output dir (for each fold's own background sample)")
    shap_parser.add_argument("--learner-dir", required=True, help="Folder with the learner's task .wav/.json files")
    shap_parser.add_argument("--output-dir", default=None, help="Where to save the .pkl attribution + .png plot")
    shap_parser.add_argument("--post-processing", default=None, choices=["mean", "median"],
                              help="Override every fold's own aggregation strategy (default: each fold expert's own setting)")
    shap_parser.add_argument("--transcripts-json", default=None,
                              help="Optional JSON {task_id: transcript}, only used by --feature-set articulation")
    shap_parser.add_argument("--seed", type=int, default=SEED)
    shap_parser.set_defaults(func=run_shap)

    hull_parser = subparsers.add_parser("convex-hull", help="Articulation vowel-space convex hull plot.")
    hull_parser.add_argument("--learner-dir", required=True, help="Folder with the learner's task .wav/.json files")
    hull_parser.add_argument("--output-dir", default=None, help="Where to save hull.pkl + hull.png")
    hull_parser.set_defaults(func=run_convex_hull)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
