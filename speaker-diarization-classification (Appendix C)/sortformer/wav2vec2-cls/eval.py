"""
Eval - Sortformer + Wav2Vec2 speaker classification

Evaluates the best saved Sortformer + Wav2Vec2 pipeline on the held-out test
manifest: diarizes each test recording with Sortformer, classifies each
predicted segment with the fine-tuned Wav2Vec2 model, and reports PR-AUC /
precision / recall / F1 at the registry's saved threshold.

Requires the model registry (Sortformer checkpoint, fine-tuned Wav2Vec2
model, threshold, params) to already be populated -- see `train.py`.

Usage:
    python eval.py --device cuda
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from common.utils import MIN_DURATION, MODEL_REGISTRY_DIR, SAMPLING_RATE, ModelRegistry, classify_segment_wav2vec2, get_y_true_by_frame, load_model_registry, set_seed

TEST_MANIFEST_PATH = "../../data/sensitive/nemo-configs/test_manifest.json"


def diarize_test_manifest(registry: ModelRegistry, manifest_path: str = TEST_MANIFEST_PATH, device: str = "cuda"):
    """
    Runs Sortformer diarization over every entry in the test manifest.

    Returns:
        (segments, entries): parallel lists -- `segments[i]` is the list of
        predicted "start end label" strings for `entries[i]`.
    """
    from nemo.collections.asr.models import SortformerEncLabelModel

    diar_model = SortformerEncLabelModel.load_from_checkpoint(
        registry.sortformer_checkpoint_path, map_location=device, strict=False
    )
    diar_model.eval()

    segments, entries = [], []
    with open(manifest_path, "r") as f:
        for line in f.readlines():
            entry = json.loads(line)
            predicted_segment = diar_model.diarize(
                audio=entry["audio_filepath"], postprocessing_yaml=registry.postprocessing_yaml,
                batch_size=1, include_tensor_outputs=False,
            )[0]
            segments.append(predicted_segment)
            entries.append(entry)
    return segments, entries


def evaluate_test_set(registry: ModelRegistry, segments: list, entries: list,
                       frame_size_ms: int = 10, device: str = "cuda") -> dict:
    """
    Scores PR-AUC/precision/recall/F1 across the test manifest, classifying
    each predicted Sortformer segment with the registry's fine-tuned
    Wav2Vec2 model.

    Returns:
        dict with keys "test_prauc", "test_precision", "test_recall", "test_f1_score".
    """
    import librosa

    y_true_arr, y_score_arr, y_binary_arr = None, None, None

    for entry, segment_list in zip(entries, segments):
        label_json_path = str(Path(entry["audio_filepath"]).with_suffix(".json"))
        audio_path = entry["audio_filepath"]
        full_duration = librosa.get_duration(path=audio_path)
        y, sr = librosa.load(audio_path, sr=SAMPLING_RATE)

        frames = int(np.ceil(full_duration * 1000 / frame_size_ms))
        y_score = np.zeros(frames, dtype=np.float32)
        y_binary = np.zeros(frames, dtype=np.float32)

        for segment_str in segment_list:
            segment_start, segment_end, _ = segment_str.split(" ")
            start_time = max(0, float(segment_start))
            end_time = min(float(segment_end), full_duration - 1e-4)
            if end_time - start_time < MIN_DURATION:
                continue

            start_sample = int(np.floor(start_time * sr))
            end_sample = int(np.ceil(end_time * sr))
            proba = classify_segment_wav2vec2(
                y[start_sample:end_sample], registry.feature_extractor, registry.classifier_model,
                sr=sr, device=device,
            )

            start_frame = max(0, int(np.floor(start_time * 1000 / frame_size_ms)))
            end_frame = min(frames, int(np.ceil(end_time * 1000 / frame_size_ms)))
            y_score[start_frame:end_frame] = proba
            if proba >= registry.threshold:
                y_binary[start_frame:end_frame] = 1.0

        y_true = get_y_true_by_frame(label_json_path, audio_path, frame_size_ms=frame_size_ms)
        y_true_arr = y_true if y_true_arr is None else np.hstack((y_true_arr, y_true))
        y_score_arr = y_score if y_score_arr is None else np.hstack((y_score_arr, y_score))
        y_binary_arr = y_binary if y_binary_arr is None else np.hstack((y_binary_arr, y_binary))

    return {
        "test_prauc": float(average_precision_score(y_true_arr, y_score_arr)),
        "test_precision": float(precision_score(y_true_arr, y_binary_arr)),
        "test_recall": float(recall_score(y_true_arr, y_binary_arr)),
        "test_f1_score": float(f1_score(y_true_arr, y_binary_arr)),
    }


def log_and_save_metrics(registry: ModelRegistry, metrics: dict, registry_dir: str = MODEL_REGISTRY_DIR) -> None:
    """Logs metrics to the active MLflow run and merges them into the registry's model_metrics.json."""
    import mlflow

    mlflow.log_params({
        "finetuned": registry.params["sortformer_finetuned"],
        "classifier": "wav2vec2-finetuned",
        "lr": registry.params["wav2vec2_learning_rate"],
        "warmup_ratio": registry.params["wav2vec_2_warmup_ratio"],
        "freeze_fe": registry.params["wav2vec2_freeze_feature_extractor"],
        "postprocessing_yaml": registry.postprocessing_name,
    })
    for key, value in metrics.items():
        mlflow.log_metric(key, value)

    metrics_path = os.path.join(registry_dir, "model_metrics.json")
    try:
        with open(metrics_path, "r") as f:
            current_metrics = json.load(f)
    except FileNotFoundError:
        current_metrics = {}

    current_metrics.update(metrics)
    with open(metrics_path, "w") as f:
        json.dump(current_metrics, f)


def evaluate(registry: ModelRegistry, manifest_path: str = TEST_MANIFEST_PATH,
             registry_dir: str = MODEL_REGISTRY_DIR, device: str = "cuda") -> dict:
    """Diarizes + evaluates the test manifest under one MLflow run, and saves the resulting metrics."""
    import mlflow

    exp_name = (
        f"sortformer_finetuned={registry.params['sortformer_finetuned']}_"
        f"wav2vec2-finetuned_postprocessing={registry.postprocessing_name}_test"
    )
    print(exp_name)

    with mlflow.start_run(run_name=exp_name):
        segments, entries = diarize_test_manifest(registry, manifest_path, device=device)
        metrics = evaluate_test_set(registry, segments, entries, device=device)
        log_and_save_metrics(registry, metrics, registry_dir)

    return metrics


def main():
    """Evaluates the best saved Sortformer + Wav2Vec2 pipeline on the test set and saves the results."""
    parser = argparse.ArgumentParser(
        description="Evaluate the best saved Sortformer + Wav2Vec2 pipeline on the held-out test set.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python eval.py --device cuda
        """,
    )
    parser.add_argument("--device", default="cuda", help="Which device to use (default: cuda)")
    parser.add_argument("--registry-dir", default=MODEL_REGISTRY_DIR, help="Model registry directory")
    parser.add_argument("--manifest-path", default=TEST_MANIFEST_PATH, help="Test manifest to evaluate against")
    args = parser.parse_args()

    set_seed()
    import mlflow

    mlflow.set_experiment("Speaker_Diarization")

    registry = load_model_registry(args.registry_dir, device=args.device)
    metrics = evaluate(registry, args.manifest_path, args.registry_dir, device=args.device)

    print("=== Test metrics ===")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()
