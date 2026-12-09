import json
from glob import glob
from nemo.collections.asr.models import SortformerEncLabelModel, EncDecSpeakerLabelModel
import librosa
import numpy as np
import torch
import faiss
import argparse
import tempfile
import soundfile as sf

with open("../../model_registry/speaker_classification/model_threshold.json", "r") as f:
    BEST_THRESHOLD = json.load(f)["binary_threshold"]

with open("../../model_registry/speaker_classification/model_params.json", "r") as f:
    BEST_PARAMS = json.load(f)

POSTPROCESSING_YAML = "../../model_registry/speaker_classification/sortformer/sortformer_diar_4spk-v1_dihard3-dev.yaml"
SORTFORMER_CHECKPOINT_PATH = glob("../../model_registry/speaker_classification/sortformer/*.ckpt")[0]
MIN_DURATION = 0.025
SAMPLING_RATE = 16000
BEST_K = BEST_PARAMS["faiss_k"]

# Load models
BEST_SORTFORMER = SortformerEncLabelModel.load_from_checkpoint(
        SORTFORMER_CHECKPOINT_PATH,
        map_location='cuda',
        strict=False)
BEST_SORTFORMER.eval()
BEST_POSTPROCESSING = "../../model_registry/speaker_classification/sortformer/sortformer_diar_4spk-v1_dihard3-dev.yaml"
BEST_POSTPROCESSING_NAME = "dihard"

BEST_FAISS_INDEX = faiss.read_index("../../model_registry/speaker_classification/faiss/index.faiss")
BEST_BANK_LABELS = np.load("../../model_registry/speaker_classification/faiss/labels.npy")

BEST_EMBEDDING_MODEL = EncDecSpeakerLabelModel.from_pretrained(BEST_PARAMS["embedding_model_name"])
BEST_EMBEDDING_MODEL.eval()

def embed_segment(y_segment, device="cuda"):
    """
    Extracts a single speaker embedding for a raw audio segment array by writing
    it to a temporary wav file (NeMo's embedding extraction expects a filepath).
    """
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp_file:
        sf.write(tmp_file.name, y_segment, SAMPLING_RATE)
        with torch.no_grad():
            embedding = BEST_EMBEDDING_MODEL.get_embedding(tmp_file.name)
    return embedding.squeeze().cpu().numpy()

# To-do: Concatenate y-array to form segments; Create dictionary where keys are each task number (1-1-0, e.g.)
def inference(filepath, device="cuda"):
    diar_model = SortformerEncLabelModel.load_from_checkpoint(
        SORTFORMER_CHECKPOINT_PATH,
        map_location=device,
        strict=False)
    diar_model.eval()
    
    predicted_segments = diar_model.diarize(
        audio=filepath,
        postprocessing_yaml=POSTPROCESSING_YAML,
        batch_size=1,
        include_tensor_outputs=False,
        verbose=False)[0]
    
    y, sr = librosa.load(filepath, sr=SAMPLING_RATE)
    full_duration = librosa.get_duration(path=filepath)
    
    student_segments = []
    for segment in predicted_segments:
        segment_start, segment_end, _ = segment.split(" ")
        start_time = max(0, float(segment_start))
        end_time = min(float(segment_end), full_duration - 1e-4)
        duration = end_time - start_time

        if duration < MIN_DURATION:
            continue

        start_frame_sr = np.floor(start_time * sr).astype(np.int32).item()
        end_frame_sr = np.ceil(end_time * sr).astype(np.int32).item()

        embedding = embed_segment(y[start_frame_sr:end_frame_sr], device=device)
        embedding = embedding.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(embedding)
        _, neighbor_idx = BEST_FAISS_INDEX.search(embedding, BEST_K)
        proba = BEST_BANK_LABELS[neighbor_idx].reshape(-1).mean()

        if proba >= BEST_THRESHOLD:
            print(f"Learner ({proba}): [{start_time:.2f}s - {end_time:.2f}s]")
            student_segments.append((start_time, end_time, proba))
        else:
            print(f"Teacher ({proba}): [{start_time:.2f}s - {end_time:.2f}s]")

    return student_segments

def main():
    """
    Main function for running inference on a single audio file.
    """
    parser = argparse.ArgumentParser(
        description="Run Sortformer + FAISS inference on a single audio file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python infer.py --audio-path /path/to/recording.wav --device cuda
        """
    )
    parser.add_argument(
        '--audio-path',
        type=str,
        required=True,
        help='Path to the audio file to run inference on'
    )
    parser.add_argument(
        '--device',
        type=str,
        default="cuda",
        help='Which device to use (Default: cuda)'
    )
    args = parser.parse_args()
    BEST_SORTFORMER.to(args.device)
    BEST_EMBEDDING_MODEL.to(args.device)
    inference(args.audio_path, device=args.device)

if __name__ == "__main__":
    main()
