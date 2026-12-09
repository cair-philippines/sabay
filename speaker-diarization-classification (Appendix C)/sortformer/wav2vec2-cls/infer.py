"""
Inference - Sortformer + Wav2Vec2 speaker classification

Runs the saved Sortformer + Wav2Vec2 pipeline on a single audio file:
diarizes speech segments with Sortformer, then classifies each segment as
student/teacher with the fine-tuned Wav2Vec2 model.

Usage:
    python infer.py --audio-path /path/to/recording.wav --device cuda
"""
import argparse

import numpy as np

from common.utils import MIN_DURATION, MODEL_REGISTRY_DIR, SAMPLING_RATE, ModelRegistry, classify_segment_wav2vec2, load_model_registry


def segment_recording(registry: ModelRegistry, audio_path: str, device: str = "cuda") -> list:
    """
    Diarizes `audio_path` with Sortformer and classifies each predicted
    segment as student/teacher with the fine-tuned Wav2Vec2 model.

    Returns:
        List of {"start": float, "end": float, "role": "student"|"teacher", "probability": float}.
    """
    import librosa
    from nemo.collections.asr.models import SortformerEncLabelModel

    diar_model = SortformerEncLabelModel.load_from_checkpoint(
        registry.sortformer_checkpoint_path, map_location=device, strict=False
    )
    diar_model.eval()

    predicted_segments = diar_model.diarize(
        audio=audio_path, postprocessing_yaml=registry.postprocessing_yaml,
        batch_size=1, include_tensor_outputs=False, verbose=False,
    )[0]

    y, sr = librosa.load(audio_path, sr=SAMPLING_RATE)
    full_duration = librosa.get_duration(path=audio_path)

    results = []
    for segment_str in predicted_segments:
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
        role = "student" if proba >= registry.threshold else "teacher"
        results.append({"start": start_time, "end": end_time, "role": role, "probability": proba})

    return results


def main():
    """Runs Sortformer + Wav2Vec2 inference on a single audio file."""
    parser = argparse.ArgumentParser(
        description="Run Sortformer + Wav2Vec2 inference on a single audio file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python infer.py --audio-path /path/to/recording.wav --device cuda
        """,
    )
    parser.add_argument("--audio-path", required=True, help="Path to the audio file to run inference on")
    parser.add_argument("--device", default="cuda", help="Which device to use (default: cuda)")
    parser.add_argument("--registry-dir", default=MODEL_REGISTRY_DIR, help="Model registry directory")
    args = parser.parse_args()

    registry = load_model_registry(args.registry_dir, device=args.device)
    results = segment_recording(registry, args.audio_path, device=args.device)

    print(f"=== Predicted segments for {args.audio_path} ===")
    for r in results:
        label = "Learner" if r["role"] == "student" else "Teacher"
        print(f"  {label} ({r['probability']:.3f}): [{r['start']:.2f}s - {r['end']:.2f}s]")

    return results


if __name__ == "__main__":
    main()
