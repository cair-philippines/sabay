"""
[4/4] 
MarbleNet Student Segment Extraction

- This script runs the trained MarbleNet model to student speech segments as time-stamped JSON and a binary frame mask (.npy).
- Does the following steps:
    * WAV -> raw logits @ 20 ms
    * Upsample to 10 ms
    * Median filter (ker=9)
    * Threshold 
    * Binary frame masking
    * Grouping into timestamp segments

Sample run:
```
Single file:
python infer.py \
    --input       path/to/audio.wav \
    --model_path  models/marblenet/checkpoints/fold3_best.pt \
    --threshold   0.1352 \
    --output_dir  data/postprocessed
 
Directory of WAV files:
python infer.py \
    --input       data/processed/wav \
    --model_path  models/marblenet/checkpoints/fold3_best.pt \
    --threshold   0.1352 \
    --output_dir  data/postprocessed

Load threshold from eval.py output:
python infer.py \
    --input           data/processed/wav \
    --model_path      models/marblenet/checkpoints/fold3_best.pt \
    --threshold_json  models/marblenet/threshold.json \
    --output_dir      data/postprocessed
 
Optional flags:
    --kernel_size  9        Median filter kernel size (must be odd).
    --sample_rate  16000
    --extensions   .wav     Space-separated list if --input is a directory.
    --no_save               Print results only, do not write output files.
```
"""

## Preamble
import argparse
import json
import librosa
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from scipy.signal import medfilt
from nemo.collections.asr.models import EncDecFrameClassificationModel
from nemo.utils import logging as nemo_logging
 
nemo_logging.set_verbosity(nemo_logging.ERROR)

## Constants
NUM_CLASSES = 3
LABEL_NAMES = {0: "silence", 1: "student", 2: "teacher"}
SAMPLE_RATE = 16000

## Load model
def load_model(model_path, device) -> EncDecFrameClassificationModel:
    """
    Build the MarbleNet 3-class model from the pretrained base, then load the fine-tuned state dict from model_path.
    Loss weights are stripped before loading (not needed for inference).
    """
    print(f"Loading model from: {model_path}")
 
    # Build the patched architecture
    model = EncDecFrameClassificationModel.from_pretrained(model_name="vad_multilingual_frame_marblenet").cpu()
    model.decoder.layer0 = nn.Linear(in_features=128, out_features=NUM_CLASSES, bias=True)
    model._cfg.labels = list(LABEL_NAMES.values())
 
    # Load weights, skipping the loss layer
    state_dict = torch.load(model_path, map_location="cpu")
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith("loss")}
    model.load_state_dict(state_dict, strict=False)
 
    model.to(device).eval()
    print("Model loaded and set to eval mode.")
    return model

## Inference
def run_inference(wav_path, model, device, sample_rate=SAMPLE_RATE):
    """
    Load a WAV file and return raw logits [T, 3] at 20 ms frame hops.
    """
    audio, _ = librosa.load(str(wav_path), sr=sample_rate, mono=True)
    audio_tensor = torch.tensor(audio, dtype=torch.float32).unsqueeze(0).to(device)
    length_tensor = torch.tensor([audio_tensor.shape[1]], dtype=torch.long).to(device)

    with torch.no_grad():
        logits = model(input_signal=audio_tensor, input_signal_length=length_tensor)
 
    logits_np = logits.squeeze(0).cpu().numpy()  # [T, 3]
    duration  = len(audio) / sample_rate
    return logits_np, audio, duration
 
def upsample_to_10ms(logits_20ms):
    """
    Repeat each frame twice to go from 20ms to 10ms resolution.
    """
    return np.repeat(logits_20ms, repeats=2, axis=0)
 
def to_student_probs(logits_20ms):
    """
    Upsample → softmax → return student (class 1) probabilities.
    """
    logits_10ms = upsample_to_10ms(logits_20ms)
    probs = np.exp(logits_10ms) / np.exp(logits_10ms).sum(axis=1, keepdims=True)
    return probs[:, 1]
 
def to_binary_frames(student_probs, threshold, kernel_size):
    """
    Median filter → threshold → binary frame mask.
    """
    smoothed = medfilt(student_probs, kernel_size=kernel_size)
    return (smoothed >= threshold).astype(np.int32)
 

def binary_to_segments(binary_frames, frame_hop=0.01):
    """
    Convert a binary frame array into a list of (start_sec, end_sec) tuples.
    """
    segments   = []
    in_segment = False
    start_idx  = 0
 
    for i, val in enumerate(binary_frames):
        if val == 1 and not in_segment:
            in_segment = True
            start_idx  = i
        elif val == 0 and in_segment:
            in_segment = False
            segments.append(
                (round(start_idx * frame_hop, 3), round(i * frame_hop, 3)))
 
    if in_segment:
        segments.append(
            (round(start_idx * frame_hop, 3), round(len(binary_frames) * frame_hop, 3)))
 
    return segments

## Orchestration for an incoming file
def process_file(
    wav_path,
    model,
    device,
    threshold,
    kernel_size,
    sample_rate,
    output_dir,
    save=True):
    """
    For a given WAV file, this is the whole pipeline.
    """
    
    print(f"[FILE] {wav_path.name}")
    
    # 1. Inference
    print("[1/4] Running inference...")
    logits_20ms, audio, duration = run_inference(wav_path, model, device, sample_rate)
    print(f"Duration: {duration:.2f}s | Frames @ 20ms: {logits_20ms.shape[0]}")
 
    # 2. Upsample + softmax
    print("[2/4] Upsampling to 10ms + softmax...")
    student_probs = to_student_probs(logits_20ms)
    print(f"Frames @ 10ms: {len(student_probs)}")
 
    # 3. Smooth + threshold
    print(f"[3/4] Median filter (kernel={kernel_size}) + threshold ({threshold:.4f})...")
    binary_frames = to_binary_frames(student_probs, threshold, kernel_size)
    n_student = binary_frames.sum()
    print(f"Student frames: {n_student:,} / {len(binary_frames):,} "
          f"({n_student / len(binary_frames) * 100:.1f}%)")
 
    # 4. Group segments
    print("[4/4] Grouping into segments...")
    segments = binary_to_segments(binary_frames, frame_hop=0.01)
    print(f"Segments found: {len(segments)}")
    for i, (start, end) in enumerate(segments):
        print(f"Segment {i + 1:3d}: {start:.3f}s → {end:.3f}s "
              f"(duration={end - start:.3f}s)")
 
    # 5. Save
    if save:
        stem = wav_path.stem
        mask_dir = output_dir / "masks"
        segments_dir = output_dir / "segments"
        mask_dir.mkdir(parents=True, exist_ok=True)
        segments_dir.mkdir(parents=True, exist_ok=True)
 
        mask_path = mask_dir / f"{stem}_student_mask.npy"
        segment_path = segments_dir / f"{stem}_student_segments.json"
 
        np.save(mask_path, binary_frames)
        with open(segment_path, "w") as f:
            json.dump({"file": str(wav_path), "segments": segments}, f, indent=2)
 
        print(f"\nMask saved: {mask_path}")
        print(f"Segments saved: {segment_path}")
 
    return segments, binary_frames
 
## Main
def parse_args():
    parser = argparse.ArgumentParser(
        description="Run MarbleNet inference to extract student speech segments."
    )
 
    # Input/output
    parser.add_argument(
        "--input", required=True,
        help="Path to a single WAV file or a directory of WAV files."
    )
    parser.add_argument(
        "--output_dir", required=True,
        help="Directory where segments/ and masks/ subdirs will be created."
    )
 
    # Model
    parser.add_argument(
        "--model_path", required=True,
        help="Path to the .pt checkpoint (e.g. fold3_best.pt or global_best.pt)."
    )
 
    # Threshold: either explicit or from a JSON file produced by evaluate.py
    threshold_group = parser.add_mutually_exclusive_group(required=True)
    threshold_group.add_argument(
        "--threshold", type=float,
        help="Student probability threshold (e.g. 0.1352)."
    )
    threshold_group.add_argument(
        "--threshold_json",
        help="Path to threshold.json produced by eval.py."
    )
 
    # Post-processing
    parser.add_argument("--kernel_size",  type=int, default=9,
                        help="Median filter kernel size (must be odd). Default: 9.")
    parser.add_argument("--sample_rate",  type=int, default=SAMPLE_RATE)
 
    # Directory mode
    parser.add_argument("--extensions", nargs="+", default=[".wav"],
                        help="File extensions to process when --input is a directory.")
 
    # Misc
    parser.add_argument("--no_save", action="store_true",
                        help="Print results only; do not write output files.")
 
    return parser.parse_args()

def main():
    args = parse_args()
 
    # Resolve threshold
    if args.threshold is not None:
        threshold = args.threshold
    else:
        with open(args.threshold_json) as f:
            threshold_data = json.load(f)
        threshold = threshold_data["threshold"]
        print(f"Loaded threshold {threshold:.4f} from {args.threshold_json}")
 
    # Check whether kernel size is odd
    if args.kernel_size % 2 == 0:
        raise ValueError(f"--kernel_size must be odd, got {args.kernel_size}.")
 
    # Collect input files
    input_path = Path(args.input)
    if input_path.is_file():
        wav_files = [input_path]
    elif input_path.is_dir():
        wav_files = sorted(
            p for p in input_path.iterdir()
            if p.suffix.lower() in args.extensions
        )
        print(f"Found {len(wav_files)} file(s) in {input_path}")
    else:
        raise FileNotFoundError(f"--input path not found: {input_path}")
 
    if not wav_files:
        print("No WAV files found. Exiting.")
        return
 
    # Set device and load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model = load_model(Path(args.model_path), device)
 
    # Process files
    output_dir = Path(args.output_dir)
    results = {}
 
    for wav_path in wav_files:
        try:
            segments, _ = process_file(
                wav_path = wav_path,
                model = model,
                device = device,
                threshold = threshold,
                kernel_size = args.kernel_size,
                sample_rate = args.sample_rate,
                output_dir = output_dir,
                save = not args.no_save,
            )
            results[wav_path.name] = {"n_segments": len(segments), "status": "ok"}
        
        except Exception as e:
            print(f"[ERROR] Failed on {wav_path.name}: {e}")
            results[wav_path.name] = {"status": "error", "error": str(e)}
 
    # Summary
    print(f"\n{'='*60}")
    print(f"Summary: {len(wav_files)} file(s) processed")
    
    ok = sum(1 for r in results.values() if r["status"] == "ok")
    error = len(results) - ok
    print(f"Success: {ok} | Errors: {error}")
    
    if error > 0:
        for fname, r in results.items():
            if r["status"] == "error":
                print(f"FAILED: {fname} — {r['error']}")
    
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
    


