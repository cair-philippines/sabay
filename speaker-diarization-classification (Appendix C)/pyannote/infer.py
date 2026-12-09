"""
Inference - PyAnnote Segmentation

Runs the fine-tuned speaker-diarization pipeline on a single new audio file:
    1. Loads the community-1 pipeline with a fine-tuned segmentation checkpoint
    2. Predicts speech turns (diarization)
    3. Embeds each turn with the WeSpeaker embedding model
    4. Classifies each turn as student/teacher via FAISS k-NN against a bank
       of labeled training embeddings, using a chosen probability threshold
       (see `eval.py` for how to pick that threshold)

Usage:
    python inference.py --checkpoint ../../models/pyannote-custom/fold_1/checkpoints/epoch=19.ckpt \
                         --embedding-model ../../models/wespeaker-voxceleb-resnet34-LM/pytorch_model.bin \
                         --embeddings-dir ../../data/sensitive/wespeaker-voxceleb-resnet34-LM-embeddings \
                         --fold 1 \
                         --audio-path /path/to/recording.wav \
                         --threshold 0.5
"""
import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import set_seed, SEED  # noqa: E402

MIN_DURATION = 0.025


def load_pipeline(checkpoint_path: str, base_pipeline: str):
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


def segment_audio(
    audio_path: str,
    pipeline,
    inference,
    index,
    yb: np.ndarray,
    k: int = 5,
    threshold: float = 0.5,
    min_speakers: int = 1,
    max_speakers: int = 2,
):
    import librosa
    from pyannote.core import Segment
    import faiss

    y, sr = librosa.load(audio_path, sr=16000)
    full_duration = librosa.get_duration(path=audio_path)

    output = pipeline(audio_path, min_speakers=min_speakers, max_speakers=max_speakers)

    results = []
    for segment, _ in output.exclusive_speaker_diarization:
        start_time = max(0, segment.start)
        end_time = min(segment.end, full_duration - 1e-4)
        duration = end_time - start_time
        if duration < MIN_DURATION:
            continue

        embedding = inference.crop(audio_path, Segment(start_time, end_time))
        embedding = embedding.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(embedding)
        _, neighbor_idx = index.search(embedding, k)
        proba = yb[neighbor_idx].reshape(-1).mean()

        role = "student" if proba >= threshold else "teacher"
        results.append(
            {
                "start": float(start_time),
                "end": float(end_time),
                "role": role,
                "probability": float(proba),
            }
        )
    return results


def main(
    checkpoint: str,
    embedding_model: str,
    embeddings_dir: str,
    base_pipeline: str,
    fold: int,
    audio_path: str,
    k: int,
    threshold: float,
    seed: int = SEED,
):
    set_seed(seed)

    with open(os.path.join(embeddings_dir, "list_training.pkl"), "rb") as f:
        list_training = pickle.load(f)
    xb, yb = list_training[fold - 1]

    index = train_faiss_index(np.asarray(xb))
    pipeline = load_pipeline(checkpoint, base_pipeline=base_pipeline)
    inference = load_embedding_inference(embedding_model)

    results = segment_audio(audio_path, pipeline, inference, index, np.asarray(yb), k=k, threshold=threshold)

    print(f"=== Predicted segments for {audio_path} ===")
    for r in results:
        print(f"  [{r['start']:6.2f}s - {r['end']:6.2f}s] {r['role']} (p={r['probability']:.3f})")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run fine-tuned pyannote diarization + role classification.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--embedding-model", default="../../models/wespeaker-voxceleb-resnet34-LM/pytorch_model.bin")
    parser.add_argument("--embeddings-dir", default="../../data/sensitive/wespeaker-voxceleb-resnet34-LM-embeddings")
    parser.add_argument(
        "--base-pipeline", default="../../models/pyannote-speaker-diarization-community-1"
    )
    parser.add_argument("--fold", type=int, required=True, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--audio-path", required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    main(
        args.checkpoint,
        args.embedding_model,
        args.embeddings_dir,
        args.base_pipeline,
        args.fold,
        args.audio_path,
        args.k,
        args.threshold,
        args.seed,
    )
