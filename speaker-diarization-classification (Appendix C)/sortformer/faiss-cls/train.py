"""
Train - Sortformer + FAISS speaker classification

Builds/tunes the FAISS k-NN classification layer on top of a Sortformer
diarization model that's already been fine-tuned per fold (see the module
docstring below for the bash command). Either sweeps the FAISS neighbor
count `k`, or trains with a fixed default `k`, across all 5 folds, then
saves the best fold's Sortformer checkpoint + FAISS index/labels/threshold
to the model registry.

Run this first for Sortformer using bash in the
`models/diar-sortformer-4spk-v1-script` directory:

    mkdir -p "../sortformer-custom"
    for fold_no in 1 2 3 4 5; do
        echo "=== Training fold ${fold_no} ==="
        python ./sortformer_diar_train.py \\
            --config-path=. \\
            --config-name=sortformer_diarizer_hybrid_loss_4spk-v1.yaml \\
            trainer.precision=bf16-mixed \\
            trainer.devices=1 \\
            model.train_ds.manifest_filepath="../../data/sensitive/nemo-configs/fold_${fold_no}/training_manifest.json" \\
            model.validation_ds.manifest_filepath="../../data/sensitive/nemo-configs/fold_${fold_no}/val_manifest.json" \\
            exp_manager.name=train_${fold_no} \\
            exp_manager.exp_dir="../sortformer-custom"
    done

Then run `preparations.py` so both the NeMo manifests/RTTMs and the per-fold
FAISS embedding banks (`../../data/sensitive/faiss-embeddings/fold_*`) exist.

Usage:
    python train.py --sweep
    python train.py --train-default
"""
import argparse
import json
import os
import pickle
import re
import shutil
from glob import glob
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from common.utils import (
    DEFAULT_EMBEDDING_MODEL_NAME,
    MIN_DURATION,
    MODEL_REGISTRY_DIR,
    SAMPLING_RATE,
    build_faiss_index,
    classify_segment_faiss,
    get_embedding_model,
    get_y_true_by_frame,
    set_seed,
)

SORTFORMER_CUSTOM_DIR = "../sortformer-custom"
NEMO_CONFIGS_DIR = "../../data/sensitive/nemo-configs"
FAISS_EMBEDDINGS_DIR = "../../data/sensitive/faiss-embeddings"
POSTPROCESSING_YAML = "../../models/sortformer-custom/sortformer_diar_4spk-v1_dihard3-dev.yaml"
N_FOLDS = 5
K_VALUES = [1, 3, 5, 10, 15]
DEFAULT_K = 5


def collect_best_checkpoints(sortformer_custom_dir: str = SORTFORMER_CUSTOM_DIR, n_folds: int = N_FOLDS) -> dict:
    """Finds each fold's best (highest val_f1_acc) Sortformer checkpoint."""
    checkpoints = {}
    for n in range(1, n_folds + 1):
        best_path, best_val_f1_acc = None, -1
        pattern = os.path.join(sortformer_custom_dir, f"train_{n}", "checkpoints", f"train_{n}--val_f1_acc=*-epoch=*.ckpt")
        for model_path in glob(pattern):
            val_f1_acc = float(re.search(r"\d\.\d+", Path(model_path).stem).group(0))
            if val_f1_acc > best_val_f1_acc:
                best_path, best_val_f1_acc = model_path, val_f1_acc
        if best_path is None:
            raise FileNotFoundError(f"No Sortformer checkpoint found for fold {n} matching {pattern!r}")
        checkpoints[f"fold_{n}"] = best_path
    return checkpoints


def load_embedding_bank(fold_no: int, split: str, embeddings_dir: str = FAISS_EMBEDDINGS_DIR):
    """Loads a fold's pre-computed FAISS embedding bank (built by `preparations.py`)."""
    bank_path = os.path.join(embeddings_dir, f"fold_{fold_no}_{split}_bank.pkl")
    with open(bank_path, "rb") as f:
        return pickle.load(f)  # (embeddings, labels)


def generate_sortformer_outputs(fold_no: int, dict_checkpoints: dict, output_cache: dict,
                                 postprocessing_yaml: str = POSTPROCESSING_YAML, device: str = "cuda"):
    """
    Runs (or returns a cached copy of) Sortformer diarization over one fold's
    validation manifest.

    `output_cache` is passed in explicitly by the caller (rather than kept as
    module-level global state) so repeated sweep iterations over the same
    fold can reuse expensive diarization results without re-running them.

    Returns:
        (segments, val_entries): parallel lists of predicted segment strings
        and their corresponding manifest entries.
    """
    cache_key = fold_no
    if cache_key in output_cache:
        return output_cache[cache_key]

    from nemo.collections.asr.models import SortformerEncLabelModel

    diar_model = SortformerEncLabelModel.load_from_checkpoint(
        dict_checkpoints[f"fold_{fold_no}"], map_location=device, strict=False
    )
    diar_model.eval()

    segments, val_entries = [], []
    manifest_path = os.path.join(NEMO_CONFIGS_DIR, f"fold_{fold_no}", "val_manifest.json")
    with open(manifest_path, "r") as f:
        for line in f.readlines():
            entry = json.loads(line)
            predicted_segment = diar_model.diarize(
                audio=entry["audio_filepath"], postprocessing_yaml=postprocessing_yaml,
                batch_size=1, include_tensor_outputs=False,
            )[0]
            segments.append(predicted_segment)
            val_entries.append(entry)

    output_cache[cache_key] = (segments, val_entries)
    return output_cache[cache_key]


def evaluate_fold_prauc(val_entries: list, outputs: list, index, bank_labels: np.ndarray, embedding_model,
                         k: int = DEFAULT_K, frame_size_ms: int = 10, device: str = "cuda"):
    """
    Evaluates PR-AUC across one fold's validation entries, classifying each
    predicted Sortformer segment via FAISS k-NN vote against `index`/`bank_labels`.

    Returns:
        (val_prauc, y_true_arr, y_score_arr)
    """
    import librosa

    y_true_arr, y_score_arr = None, None

    for entry, output in zip(val_entries, outputs):
        label_json_path = str(Path(entry["audio_filepath"]).with_suffix(".json"))
        audio_path = entry["audio_filepath"]
        full_duration = librosa.get_duration(path=audio_path)
        y, sr = librosa.load(audio_path, sr=SAMPLING_RATE)

        frames = int(np.ceil(full_duration * 1000 / frame_size_ms))
        y_score = np.zeros(frames, dtype=np.float32)

        for segment_str in output:
            segment_start, segment_end, _ = segment_str.split(" ")
            start_time = max(0, float(segment_start))
            end_time = min(float(segment_end), full_duration - 1e-4)
            if end_time - start_time < MIN_DURATION:
                continue

            start_sample = int(np.floor(start_time * sr))
            end_sample = int(np.ceil(end_time * sr))
            proba = classify_segment_faiss(
                y[start_sample:end_sample], embedding_model, index, bank_labels, k, sr=sr, device=device
            )

            start_frame = max(0, int(np.floor(start_time * 1000 / frame_size_ms)))
            end_frame = min(frames, int(np.ceil(end_time * 1000 / frame_size_ms)))
            y_score[start_frame:end_frame] = proba

        y_true = get_y_true_by_frame(label_json_path, audio_path, frame_size_ms=frame_size_ms)
        y_true_arr = y_true if y_true_arr is None else np.hstack((y_true_arr, y_true))
        y_score_arr = y_score if y_score_arr is None else np.hstack((y_score_arr, y_score))

    val_prauc = average_precision_score(y_true_arr, y_score_arr)
    return val_prauc, y_true_arr, y_score_arr


def log_mlflow_params_metrics(**kwargs) -> None:
    """Logs each kwarg as an MLflow metric (if it's a val_prauc/test result) or a param otherwise."""
    import mlflow

    for key, value in kwargs.items():
        if "val_prauc" in key or "test" in key:
            mlflow.log_metric(key, value)
        else:
            mlflow.log_param(key, value)


def sweep(dict_checkpoints: dict, k_values: list = K_VALUES, device: str = "cuda"):
    """
    Sweeps the FAISS neighbor count `k` across all 5 folds and returns the
    best-found (by mean validation PR-AUC) `k`.

    Returns:
        (best_params, best_prauc_mean, best_prauc_std)
    """
    import mlflow

    output_cache = {}
    embedding_model = get_embedding_model(DEFAULT_EMBEDDING_MODEL_NAME, device=device)

    exp_name = "Sortformer_finetuned=True_faiss_postprocessing=dihard"
    dict_metrics = {}

    print(exp_name)
    with mlflow.start_run(run_name=exp_name):
        for n in range(1, N_FOLDS + 1):
            print(f"{exp_name}_Fold_{n}")
            outputs, val_entries = generate_sortformer_outputs(n, dict_checkpoints, output_cache, device=device)

            train_embeddings, train_labels = load_embedding_bank(n, "training")
            index = build_faiss_index(train_embeddings)

            for k in k_values:
                run_name = f"{exp_name}_FoldNo_{n}_k={k}"
                val_prauc, _, _ = evaluate_fold_prauc(val_entries, outputs, index, train_labels, embedding_model, k=k)

                with mlflow.start_run(run_name=run_name, nested=True):
                    params = {"finetuned": True, "classifier": "faiss-knn", "val_prauc": val_prauc, "k": k,
                              "postprocessing_yaml": "dihard"}
                    log_mlflow_params_metrics(**params)

                hashable_params = json.dumps({k: v for k, v in params.items() if k != "val_prauc"}, sort_keys=True)
                dict_metrics.setdefault(hashable_params, []).append(val_prauc)

        for hashable_params, val_praucs in dict_metrics.items():
            with mlflow.start_run(run_name=f"{exp_name}_k={json.loads(hashable_params)['k']}_summary", nested=True):
                mlflow.log_metric("val_prauc_mean", float(np.mean(val_praucs)))
                if len(val_praucs) > 1:
                    mlflow.log_metric("val_prauc_std", float(np.std(val_praucs, ddof=1)))

    mean_by_params = {params: float(np.mean(v)) for params, v in dict_metrics.items()}
    std_by_params = {params: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for params, v in dict_metrics.items()}
    ranked = sorted(mean_by_params.items(), key=lambda item: item[1], reverse=True)

    for rank, (params, mean_prauc) in enumerate(ranked[:3], start=1):
        print(f"Top {rank}")
        print(f"Params: {params}")
        print(f"Validation PR-AUC (mean): {mean_prauc} +- ({std_by_params[params]})")
        print("-----")

    best_params = json.loads(ranked[0][0])
    return best_params, ranked[0][1], std_by_params[ranked[0][0]]


def train_default(dict_checkpoints: dict, k: int = DEFAULT_K, device: str = "cuda"):
    """
    Builds/evaluates the FAISS pipeline with a fixed, default `k` across all
    5 folds.

    Returns:
        (val_prauc, fold_y_true, fold_y_pred, pooled_y_true, pooled_y_pred, best_params)
        where `fold_y_*` are keyed by fold number and `pooled_y_*` are the
        pooled (all-folds-concatenated) arrays.
    """
    import mlflow

    output_cache = {}
    embedding_model = get_embedding_model(DEFAULT_EMBEDDING_MODEL_NAME, device=device)

    exp_name = "Sortformer_finetuned=True_faiss_postprocessing=dihard"
    fold_y_true, fold_y_pred = {}, {}
    pooled_y_true, pooled_y_pred = None, None

    print(exp_name)
    with mlflow.start_run(run_name=exp_name):
        for n in range(1, N_FOLDS + 1):
            outputs, val_entries = generate_sortformer_outputs(n, dict_checkpoints, output_cache, device=device)

            train_embeddings, train_labels = load_embedding_bank(n, "training")
            index = build_faiss_index(train_embeddings)

            val_prauc, y_true_arr, y_score_arr = evaluate_fold_prauc(
                val_entries, outputs, index, train_labels, embedding_model, k=k
            )

            with mlflow.start_run(run_name=f"{exp_name}_Fold_{n}_k={k}", nested=True):
                log_mlflow_params_metrics(
                    finetuned=True, classifier="faiss-knn", val_prauc=val_prauc, k=k, postprocessing_yaml="dihard"
                )

            fold_y_true[n] = y_true_arr
            fold_y_pred[n] = y_score_arr
            pooled_y_true = y_true_arr if pooled_y_true is None else np.hstack((pooled_y_true, y_true_arr))
            pooled_y_pred = y_score_arr if pooled_y_pred is None else np.hstack((pooled_y_pred, y_score_arr))

    val_prauc = average_precision_score(pooled_y_true, pooled_y_pred)
    best_params = {"finetuned": True, "classifier": "faiss-knn", "k": k, "postprocessing_yaml": "dihard"}
    return val_prauc, fold_y_true, fold_y_pred, pooled_y_true, pooled_y_pred, best_params


def get_best_threshold_and_metrics(y_true, y_pred, beta: float = 1.0):
    """Finds the classification threshold that maximizes the F-beta score."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred)
    fbeta_scores = (1 + beta**2) * ((precision * recall) / ((beta**2 * precision) + recall))
    best_idx = np.argmax(fbeta_scores)
    return thresholds[best_idx], precision[best_idx], recall[best_idx], fbeta_scores[best_idx]


def get_best_fold_and_threshold(fold_y_true: dict, fold_y_pred: dict, beta: float = 1.0):
    """Picks the fold whose own best F-beta threshold is highest, and returns (best_fold, best_threshold)."""
    thresholds, fbetas = [], []
    for fold_no in fold_y_true:
        threshold, _, _, fbeta = get_best_threshold_and_metrics(fold_y_true[fold_no], fold_y_pred[fold_no], beta=beta)
        thresholds.append(threshold)
        fbetas.append(fbeta)

    best_idx = int(np.argmax(fbetas))
    fold_numbers = list(fold_y_true.keys())
    return fold_numbers[best_idx], thresholds[best_idx]


def _copy_files_only(source_dir: str, destination_dir: str) -> None:
    """Copies only the files (not subdirectories) from `source_dir` into `destination_dir`."""
    os.makedirs(destination_dir, exist_ok=True)
    for entry in os.listdir(source_dir):
        source_path = os.path.join(source_dir, entry)
        if not os.path.isfile(source_path):
            continue
        try:
            shutil.copy2(source_path, os.path.join(destination_dir, entry))
        except shutil.SameFileError:
            pass


def save_best_model_and_metrics_to_registry(best_fold: int, best_params: dict, val_metrics: dict, best_threshold: float,
                                             sortformer_custom_dir: str = SORTFORMER_CUSTOM_DIR,
                                             registry_dir: str = MODEL_REGISTRY_DIR) -> None:
    """Saves the best fold's Sortformer checkpoint + FAISS index/labels/threshold/metrics to the model registry."""
    model_metrics = {
        "val_prauc_mean": best_params["val_prauc_mean"],
        "val_prauc_std": best_params["val_prauc_std"],
        "val_precision": val_metrics["val_precision"],
        "val_recall": val_metrics["val_recall"],
        "val_f1_score": val_metrics["val_f1_score"],
    }
    model_params = {
        "faiss_classifier": "faiss-knn",
        "faiss_k": best_params["k"],
        "faiss_metric": "cosine",
        "embedding_model_name": DEFAULT_EMBEDDING_MODEL_NAME,
        "sortformer_finetuned": True,
        "sortformer_postprocessing": "dihard",
        "sortformer_batch_size": 4,
        "sortformer_num_epochs": 15,
        "best_fold": best_fold,
    }
    model_threshold = {"binary_threshold": best_threshold}

    os.makedirs(registry_dir, exist_ok=True)
    with open(os.path.join(registry_dir, "model_metrics.json"), "w") as f:
        json.dump(model_metrics, f)
    with open(os.path.join(registry_dir, "model_params.json"), "w") as f:
        json.dump(model_params, f)
    with open(os.path.join(registry_dir, "model_threshold.json"), "w") as f:
        json.dump(model_threshold, f)

    dict_checkpoints = collect_best_checkpoints(sortformer_custom_dir)
    sortformer_dest_dir = os.path.join(registry_dir, "sortformer")
    os.makedirs(sortformer_dest_dir, exist_ok=True)
    shutil.copy2(dict_checkpoints[f"fold_{best_fold}"], sortformer_dest_dir)

    faiss_dest_dir = os.path.join(registry_dir, "faiss")
    os.makedirs(faiss_dest_dir, exist_ok=True)
    train_embeddings, train_labels = load_embedding_bank(best_fold, "training")
    index = build_faiss_index(train_embeddings)

    import faiss

    faiss.write_index(index, os.path.join(faiss_dest_dir, "index.faiss"))
    np.save(os.path.join(faiss_dest_dir, "labels.npy"), train_labels)


def _finalize_and_save(best_params: dict, fold_y_true: dict, fold_y_pred: dict,
                        pooled_y_true: np.ndarray, pooled_y_pred: np.ndarray,
                        val_prauc_mean: float, val_prauc_std: float) -> None:
    """Shared tail of both `--sweep` and `--train-default`: picks the best fold/threshold and saves the registry."""
    _, best_precision, best_recall, best_fbeta = get_best_threshold_and_metrics(pooled_y_true, pooled_y_pred, beta=1.0)
    best_fold, best_threshold = get_best_fold_and_threshold(fold_y_true, fold_y_pred, beta=1.0)

    best_params["val_prauc_mean"] = val_prauc_mean
    best_params["val_prauc_std"] = val_prauc_std
    val_metrics = {"val_precision": best_precision, "val_recall": best_recall, "val_f1_score": best_fbeta}

    print("--- Saving best model ---")
    save_best_model_and_metrics_to_registry(best_fold, best_params, val_metrics, best_threshold)


def main():
    """Sweeps or trains-with-defaults the Sortformer + FAISS pipeline and saves the best result to the registry."""
    parser = argparse.ArgumentParser(
        description="Build/tune the Sortformer + FAISS speaker classification pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train.py --sweep
  python train.py --train-default
        """,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sweep", action="store_true", help="Sweep hyperparameters (FAISS neighbor count k)")
    group.add_argument("--train-default", action="store_true", help="Train with the default k")
    parser.add_argument("--device", default="cuda", help="Device to run Sortformer/embedding inference on (default: cuda)")
    args = parser.parse_args()

    set_seed()
    import mlflow

    mlflow.set_experiment("Speaker_Diarization")

    dict_checkpoints = collect_best_checkpoints()

    if args.sweep:
        print("--- Starting sweep ---")
        best_params, best_prauc_mean, best_prauc_std = sweep(dict_checkpoints, device=args.device)
        print("--- Sweep results ---")
        print("Best params:", best_params)
        print(f"Best validation PR-AUC: {best_prauc_mean} ({best_prauc_std})")

        print("--- Evaluating best params across folds ---")
        val_prauc, fold_y_true, fold_y_pred, pooled_y_true, pooled_y_pred, _ = train_default(
            dict_checkpoints, k=best_params["k"], device=args.device
        )
        _finalize_and_save(best_params, fold_y_true, fold_y_pred, pooled_y_true, pooled_y_pred,
                            best_prauc_mean, best_prauc_std)
    else:
        print("--- Training with default parameters ---")
        val_prauc, fold_y_true, fold_y_pred, pooled_y_true, pooled_y_pred, best_params = train_default(
            dict_checkpoints, device=args.device
        )
        val_prauc_std = float(np.std([average_precision_score(fold_y_true[n], fold_y_pred[n]) for n in fold_y_true], ddof=1))
        _finalize_and_save(best_params, fold_y_true, fold_y_pred, pooled_y_true, pooled_y_pred, val_prauc, val_prauc_std)

    print("--- Finished training ---")


if __name__ == "__main__":
    main()
