"""
Eval - PyAnnote Segmentation

Requires:
    - `prepare_data.py` to have registered the pyannote database
    - a pickled bank of (embeddings, labels) per fold, e.g. produced by
      `build_embedding_bank()` below, at
      `<embeddings-dir>/list_training.pkl` / `list_val.pkl`
      each a list-of-folds of (X: np.ndarray[N, D], y: np.ndarray[N])

Usage:
    python eval.py --yaml-path ../../data/sensitive/protocol_database.yml \
                    --checkpoint ../../models/pyannote-custom/fold_1/checkpoints/epoch=19.ckpt \
                    --embedding-model ../../models/wespeaker-voxceleb-resnet34-LM/pytorch_model.bin \
                    --embeddings-dir ../../data/sensitive/wespeaker-voxceleb-resnet34-LM-embeddings \
                    --fold 1 --k 5
"""
import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np
from pydub import AudioSegment

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import get_y_true_by_frame, get_best_threshold_and_metrics  # noqa: E402

MIN_DURATION = 0.025  # shortest speech turn (s) worth scoring


def load_pipeline(checkpoint_path: str, base_pipeline: str = "../../models/pyannote-speaker-diarization-community-1"):
    """Loads the community-1 pipeline and swaps in a fine-tuned segmentation checkpoint."""
    from pathlib import Path
    import torch
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(base_pipeline)
    pipeline.segmentation_model["checkpoint"] = Path(checkpoint_path)
    pipeline.to(torch.device("cuda"))
    return pipeline


def load_embedding_inference(embedding_model_path: str):
    from pyannote.audio import Model, Inference
    import torch

    embedding_model = Model.from_pretrained(embedding_model_path)
    inference = Inference(embedding_model, window="whole")
    inference.to(torch.device("cuda"))
    return inference


def train_faiss_index(xb: np.ndarray):
    import faiss

    xb = xb.astype(np.float32).copy()
    faiss.normalize_L2(xb)
    index = faiss.IndexFlatIP(xb.shape[1])
    index.add(xb)
    return index


def evaluate_pipeline_prauc(
    protocol,
    pipeline,
    inference,
    index,
    yb: np.ndarray,
    data_glob_root: str,
    k: int = 5,
    frame_size_ms: int = 10,
):
    """
    Runs the pipeline over every file in `protocol.development()`, classifies each
    predicted turn via FAISS k-NN against `index`/`yb`, and returns concatenated
    frame-level (y_true, y_score) arrays for PR-AUC scoring.
    """
    from pyannote.core import Segment

    y_true_arr, y_score_arr = None, None

    for file in protocol.development():
        uri = file["uri"]
        json_path = glob.glob(f"{data_glob_root}/**/**/**/**/**/{uri}.json", recursive=True)[0]
        audio_path = glob.glob(f"{data_glob_root}/**/**/**/**/**/{uri}.wav", recursive=True)[0]
        full_duration = AudioSegment.from_file(audio_path).duration_seconds

        output = pipeline(file, min_speakers=1, max_speakers=2)

        frames = int(np.ceil(full_duration * 1000 / frame_size_ms))
        y_score = np.zeros(frames, dtype=np.float32)

        for segment, _ in output.exclusive_speaker_diarization:
            start_time = max(0, segment.start)
            end_time = min(segment.end, full_duration - 1e-4)
            if end_time - start_time < MIN_DURATION:
                continue

            embedding = inference.crop(audio_path, Segment(start_time, end_time))
            embedding = embedding.reshape(1, -1).astype(np.float32)
            import faiss

            faiss.normalize_L2(embedding)
            _, neighbor_idx = index.search(embedding, k)
            proba = yb[neighbor_idx].reshape(-1).mean()

            start_frame = max(0, int(np.floor(start_time * 1000 / frame_size_ms)))
            end_frame = min(frames, int(np.ceil(end_time * 1000 / frame_size_ms)))
            y_score[start_frame:end_frame] = proba

        y_true = get_y_true_by_frame(json_path, audio_path, frame_size_ms=frame_size_ms)

        y_true_arr = y_true if y_true_arr is None else np.hstack((y_true_arr, y_true))
        y_score_arr = y_score if y_score_arr is None else np.hstack((y_score_arr, y_score))

    return y_true_arr, y_score_arr


def main(
    yaml_path: str,
    checkpoint: str,
    embedding_model: str,
    embeddings_dir: str,
    data_glob_root: str,
    base_pipeline: str,
    fold: int,
    k: int,
    beta: float,
    metrics_out: str,
):
    from pyannote.database import registry, FileFinder
    from sklearn.metrics import average_precision_score

    registry.load_database(yaml_path)
    protocol = registry.get_protocol(
        f"MyDatabase.SpeakerDiarization.Fold_{fold}", preprocessors={"audio": FileFinder()}
    )

    with open(os.path.join(embeddings_dir, "list_training.pkl"), "rb") as f:
        list_training = pickle.load(f)  # list of (X, y) per fold

    xb, yb = list_training[fold - 1]
    index = train_faiss_index(np.asarray(xb))

    pipeline = load_pipeline(checkpoint, base_pipeline=base_pipeline)
    inference = load_embedding_inference(embedding_model)

    y_true, y_score = evaluate_pipeline_prauc(
        protocol, pipeline, inference, index, np.asarray(yb), data_glob_root, k=k
    )

    pr_auc = average_precision_score(y_true, y_score)
    best_threshold, best_precision, best_recall, best_fbeta = get_best_threshold_and_metrics(
        y_true, y_score, beta=beta
    )

    metrics = {
        "fold": fold,
        "pr_auc": float(pr_auc),
        "best_threshold": float(best_threshold),
        "best_precision": float(best_precision),
        "best_recall": float(best_recall),
        f"best_f{beta}": float(best_fbeta),
    }
    print("=== PyAnnote Evaluation ===")
    for key, value in metrics.items():
        print(f"  {key}: {value}")

    if metrics_out:
        os.makedirs(os.path.dirname(metrics_out) or ".", exist_ok=True)
        with open(metrics_out, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved metrics to {metrics_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned pyannote segmentation model.")
    parser.add_argument("--yaml-path", default="../../data/sensitive/protocol_database.yml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--embedding-model", default="../../models/wespeaker-voxceleb-resnet34-LM/pytorch_model.bin")
    parser.add_argument("--embeddings-dir", default="../../data/sensitive/wespeaker-voxceleb-resnet34-LM-embeddings")
    parser.add_argument("--data-glob-root", default="../../data/sensitive")
    parser.add_argument(
        "--base-pipeline", default="../../models/pyannote-speaker-diarization-community-1"
    )
    parser.add_argument("--fold", type=int, required=True, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--k", type=int, default=5, help="Number of FAISS neighbors")
    parser.add_argument("--beta", type=float, default=1.0, help="F-beta for threshold selection")
    parser.add_argument("--metrics-out", default=None)
    args = parser.parse_args()
    main(
        args.yaml_path,
        args.checkpoint,
        args.embedding_model,
        args.embeddings_dir,
        args.data_glob_root,
        args.base_pipeline,
        args.fold,
        args.k,
        args.beta,
        args.metrics_out,
    )
