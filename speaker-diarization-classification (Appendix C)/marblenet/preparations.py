"""
[1/4]
Data Preparation for MarbleNet Speaker Segmentation

- Converts raw M4A recordings into the WAV files, frame-level labels, data splits, and NeMo manifests that train.py expects.
- Does the following steps:
    * M4A -> WAV conversion
    * Frame-level label generation (.npy, 20ms hops)
    * Metadata assembly + merge with learner disability CSV
    * Stratified 80/20 train-val / test split, based on disability
    * Stratified 5-fold CV split on the train-val pool
    * split_record.json saved to lock the splits
    * NeMo manifests written for each fold

Sample run:
```
python prepare_data.py \
    --sensitive_dir  data/sensitive/ncr \
    --wav_dir        data/processed/wav \
    --label_dir      data/processed/labels \
    --manifest_dir   data/processed/manifests \
    --learner_csv    data/silver/Overall_Learner_Data.csv \
    --split_record   data/processed/split_record.json
 
Optional:
    --sample_rate   16000
    --frame_hop     0.02
    --n_folds       5
    --test_size     0.2
    --seed          42
    --skip_convert  (skip M4A -> WAV if WAVs already exist)
    --skip_labels   (skip label generation if .npy files already exist)
```
"""

## Preamble
import argparse
import json
import random
import subprocess
import os
import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold

## Constants
LABEL_MAP = {"Student": 1, "Teacher": 2}
LABEL_NAMES = {0: "silence", 1: "student", 2: "teacher"}

## Reproducibility
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    
## 1. M4A -> WAV
def convert_wav(input_path, output_path):
    command = [
        'ffmpeg',
        '-y',
        '-i', str(input_path),
        '-ac', '1',
        '-ar', '16000',
        '-acodec', 'pcm_s16le',
        str(output_path)
    ]
    subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

def run_conversion(sensitive_dir, wav_dir, skip):
    """
    Walk sensitive_dir recursively for .m4a files, convert each to WAV.
    The output filename encodes the folder hierarchy: {district}-{city}-{school}-{lrn}-{original_stem}.wav
    Returns a list of (m4a_path, wav_path) tuples for all files found, regardless of whether conversion was skipped.
    """
    m4a_files = sorted(sensitive_dir.rglob("*.m4a"))
    if not m4a_files:
        raise FileNotFoundError(f"No .m4a files found under {sensitive_dir}.")
    
    print(f"\n[Step 1] M4A → WAV conversion")
    print(f"Found {len(m4a_files)} .m4a file(s) under {sensitive_dir}.")
 
    converted_files = []
    skipped = 0
    converted = 0
    
    for m4a_path in m4a_files:
        parts = m4a_path.parts
        lrn_folder = parts[-2]
        school_folder = parts[-3]
        city_folder = parts[-4]
        district_folder = parts[-5]
 
        new_filename = (f"{district_folder}-{city_folder}-{school_folder}-{lrn_folder}-{m4a_path.stem}.wav")
        wav_path = wav_dir / new_filename
        converted_files.append((m4a_path, wav_path))
     
        # Safety nets
        if skip and wav_path.exists():
            skipped += 1
            continue
 
        try:
            convert_wav(m4a_path, wav_path)
            converted += 1
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] ffmpeg failed for {m4a_path.name}: {e}")
 
    print(f"Converted: {converted} | Skipped (already exists): {skipped}.")
    return converted_files
    
## 2. Frame-level Labels
def generate_labels(
    converted_files,
    label_dir,
    frame_hop,
    sample_rate,
    skip):
    """
    For each (m4a_path, wav_path) pair, reads the co-located annotation JSON and writes a .npy frame label array to label_dir.
    The annotation JSON is expected alongside the M4A file and follows the Label Studio format.
    Each result item of type "labels" contributes: frame_labels[start_frame:end_frame] = LABEL_MAP[label_name]
    Frames not covered by any annotation default to 0 (silence).
    """
    print(f"\n[Step 2] Frame-level label generation (frame_hop={frame_hop}s)")
 
    generated = 0
    skipped = 0
    missing = 0
 
    for m4a_path, wav_path in converted_files:
        label_path = label_dir / wav_path.with_suffix(".npy").name
 
        if skip and label_path.exists():
            skipped += 1
            continue
 
        json_path = m4a_path.with_suffix(".json")
        if not json_path.exists():
            print(f"[WARNING] Annotation JSON not found, skipping: {m4a_path.name}")
            missing += 1
            continue
 
        # Load WAV to get exact duration
        y, sr = librosa.load(str(wav_path), sr=None)
        duration = len(y) / sr
        num_frames = int(np.round(duration / frame_hop))
 
        frame_labels = np.zeros(num_frames, dtype=np.int64)
 
        with open(json_path, "r") as f:
            json_data = json.load(f)
 
        # Support both Label Studio export formats
        if "annotations" in json_data:
            results = json_data["annotations"][0]["result"]
        else:
            results = json_data["result"]
 
        for item in results:
            if item["type"] != "labels":
                continue
 
            start = item["value"]["start"]
            end = item["value"]["end"]
            label_name = item["value"]["labels"][0]
 
            start_frame = max(0, int(start / frame_hop))
            end_frame = min(num_frames, int(end / frame_hop))
            frame_labels[start_frame:end_frame] = LABEL_MAP.get(label_name, 0)
 
        np.save(label_path, frame_labels)
        generated += 1
 
    print(f"Generated: {generated} | Skipped (already exists): {skipped} | Missing JSONs: {missing}.")
    return generated

## 3. Metadata assembly
def build_metadata(converted_files, label_dir):
    """
    Build a DataFrame with one row per audio file, containing: wav_path, label_path, district, city, school, lrn
    LRN and location fields are parsed from the WAV filename.
    """
    print(f"\n[Step 3] Assembling file metadata")
 
    rows = []
    for _, wav_path in converted_files:
        label_path = label_dir / wav_path.with_suffix(".npy").name
        
        if not label_path.exists():
            continue
 
        parts = wav_path.stem.split("-")
        district = parts[0]
        city = parts[1]
        school = parts[2]
        lrn = parts[3]
 
        rows.append({
            "wav_path": str(wav_path),
            "label_path": str(label_path),
            "district": district,
            "city": city,
            "school": school,
            "lrn": lrn,
        })
 
    df_meta = pd.DataFrame(rows)
    print(f"Total audio files with labels: {len(df_meta)}")
    print(f"Unique LRNs: {df_meta['lrn'].nunique()}")
    return df_meta

## 4. Merge with disability dataset
def load_disability_labels(learner_csv: Path) -> pd.DataFrame:
    """
    Reads Overall_Learner_Data.csv and constructs a disability stratification label per LRN:
        0 = no disability
        1 = LD or LD+SLD
        2 = SLD only
 
    This label is crucial for stratified splitting.
    """
    df = pd.read_csv(learner_csv)
    df.dropna(inplace=True)
 
    df["Learning Disability"] = df["disabilities"].apply(lambda x: True if "Learning Disability" in x else False)
    df["Speech/Language Disorder"] = df["disabilities"].apply(lambda x: True if "Speech/Language Disorder" in x else False)
 
    df["disability_label"] = df.apply(
        lambda x:
            1 if x["Learning Disability"] and x["Speech/Language Disorder"] else
            1 if x["Learning Disability"] else
            2 if x["Speech/Language Disorder"] else
            0,
        axis=1,
    )
 
    # Rename lrn_idx → lrn for the merge
    df["lrn"] = df["lrn_idx"]
 
    print(f"\n[Step 4] Disability label distribution:")
    for label, count in df["disability_label"].value_counts().sort_index().items():
        names = {0: "none", 1: "LD (or LD+SLD)", 2: "SLD only"}
        print(f"{label} ({names[label]}): {count}")
 
    return df


def merge_metadata(df_meta, df_classes) -> pd.DataFrame:
    """
    Inner join df_meta with df_classes on 'lrn'.
    Files whose LRN has no disability record are dropped and reported.
    """
    before = len(df_meta)
    df_merged = df_meta.merge(df_classes, on="lrn", how="inner")
    dropped = before - len(df_merged)
 
    print(f"\nAudio files after join: {len(df_merged)}. Dropped {dropped} files (without a disability record).")
    return df_merged

## 5. Stratified Splitting
def make_splits(
    df_merged,
    test_size,
    n_folds,
    seed):
    """
    Holds out test_size of LRNs as a test set (stratified by disability_label).
    Applies StratifiedKFold on the remaining train+val LRNs.
    
    Splitting is done at the LRN level — all recordings of a given student stay in the same split partition. 
    This way, we prevent data leakage.
    """
    print(f"\n[Step 5] Stratified splits (test_size={test_size}, n_folds={n_folds})")
    
    df_lrn = (
        df_merged[["lrn", "disability_label"]]
        .drop_duplicates(subset="lrn", keep="first")
        .reset_index(drop=True)
    )
    
    X_lrn = df_lrn["lrn"].values
    y_strata = df_lrn["disability_label"].values
    
    # Split by LRN
    trainval_lrns, test_lrns, _, _ = train_test_split(
        X_lrn, y_strata,
        test_size=test_size,
        stratify=y_strata,
        random_state=seed,
    )
 
    df_test = df_merged[df_merged["lrn"].isin(test_lrns)].reset_index(drop=True)
    df_trainval = df_merged[df_merged["lrn"].isin(trainval_lrns)].reset_index(drop=True)
 
    print(f"Train+Val files: {len(df_trainval)} ({len(trainval_lrns)} LRNs)")
    print(f"Test files: {len(df_test)} ({len(test_lrns)} LRNs)")

    # 5-fold cv
    df_tv_lrn = df_lrn[df_lrn["lrn"].isin(trainval_lrns)].reset_index(drop=True)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
 
    fold_splits = []
    for fold_idx, (train_idx, val_idx) in enumerate(
        skf.split(df_tv_lrn["lrn"], df_tv_lrn["disability_label"])
    ):
        fold_train_lrns = df_tv_lrn.iloc[train_idx]["lrn"].values
        fold_val_lrns   = df_tv_lrn.iloc[val_idx]["lrn"].values
 
        df_fold_train = df_trainval[df_trainval["lrn"].isin(fold_train_lrns)].reset_index(drop=True)
        df_fold_val   = df_trainval[df_trainval["lrn"].isin(fold_val_lrns)].reset_index(drop=True)
        fold_splits.append((df_fold_train, df_fold_val))
 
        print(f"  Fold {fold_idx + 1}: TRAIN={len(df_fold_train)} files "
              f"({len(fold_train_lrns)} LRNs) | "
              f"VAL={len(df_fold_val)} files ({len(fold_val_lrns)} LRNs)")
 
    return df_trainval, df_test, fold_splits, df_tv_lrn, skf

## 6. Save split indices
def save_split_record(
    split_record_path,
    test_lrns,
    trainval_lrns,
    df_tv_lrn,
    skf):
    """
    Writes a JSON file that permanently locks the data splits.
    This file ensures that future retraining runs will use exactly the same splits.
    """
    
    print(f"\n[Step 6] Saving split record")
 
    split_record = {
        "test_lrns":     test_lrns.tolist(),
        "trainval_lrns": trainval_lrns.tolist(),
        "folds": [
            {
                "train_lrns": df_tv_lrn.iloc[ti]["lrn"].tolist(),
                "val_lrns":   df_tv_lrn.iloc[vi]["lrn"].tolist(),
            }
            for ti, vi in skf.split(df_tv_lrn["lrn"], df_tv_lrn["disability_label"])
        ],
    }
 
    split_record_path.parent.mkdir(parents=True, exist_ok=True)
    with open(split_record_path, "w") as f:
        json.dump(split_record, f, indent=2)
    print(f"Split record saved to: {split_record_path}.")

## 7. Create manifests
def create_manifest(df: pd.DataFrame, output_path: Path):
    """
    Write a NeMo-format manifest (one JSON object per line) for a given DataFrame of audio files.
    The "label" field is a space-separated string of per-frame class names at 20ms resolution, as required by the MarbleNet model.
    """
    with open(output_path, "w") as f:
        for _, row in df.iterrows():
            y, sr = librosa.load(row["wav_path"], sr=None)
            duration = len(y) / sr
            labels = np.load(row["label_path"])
 
            label_string = " ".join(LABEL_NAMES[int(v)] for v in labels.tolist())
 
            entry = {
                "audio_filepath": row["wav_path"],
                "duration":       duration,
                "label":          label_string,
            }
    
            f.write(json.dumps(entry) + "\n")
 
 
def write_manifests(fold_splits: list, manifest_dir: Path, df_test: pd.DataFrame):
    """
    Write train and val manifests for each fold, plus a test manifest.
    Skips a manifest if it already exists.
    """
    print(f"\n[Step 7] Writing NeMo manifests to {manifest_dir}")
 
    for fold_idx, (df_fold_train, df_fold_val) in enumerate(fold_splits):
        train_manifest = manifest_dir / f"fold{fold_idx + 1}_train.json"
        val_manifest = manifest_dir / f"fold{fold_idx + 1}_val.json"
 
        if not train_manifest.exists():
            print(f"Writing fold {fold_idx + 1} train manifest ({len(df_fold_train)} files)...")
            create_manifest(df_fold_train, train_manifest)
        else:
            print(f"Fold {fold_idx + 1} train manifest already exists, skipping.")
 
        if not val_manifest.exists():
            print(f"Writing fold {fold_idx + 1} val manifest ({len(df_fold_val)} files)...")
            create_manifest(df_fold_val, val_manifest)
        else:
            print(f"Fold {fold_idx + 1} val manifest already exists, skipping.")
 
    # Test manifest
    test_manifest = manifest_dir / "test.json"
    if not test_manifest.exists():
        print(f"Writing test manifest ({len(df_test)} files)...")
        create_manifest(df_test, test_manifest)
    else:
        print(f"Test manifest already exists, skipping.")
 
    print(f"Done.")

## Main Function
def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare data for MarbleNet speaker segmentation training."
    )
    
    # Required args
    parser.add_argument("--sensitive_dir", required=True,
                        help="Root directory of raw .m4a recordings and annotation JSONs.")
    parser.add_argument("--wav_dir",       required=True,
                        help="Output directory for converted WAV files.")
    parser.add_argument("--label_dir",     required=True,
                        help="Output directory for per-file .npy label arrays.")
    parser.add_argument("--manifest_dir",  required=True,
                        help="Output directory for NeMo manifests.")
    parser.add_argument("--learner_csv",   required=True,
                        help="Path to Overall_Learner_Data.csv (disability labels).")
    parser.add_argument("--split_record",  required=True,
                        help="Output path for split_record.json.")
    
    # Optional args
    parser.add_argument("--sample_rate",  type=int,   default=16000)
    parser.add_argument("--frame_hop",    type=float, default=0.02, help="Frame hop in seconds. Default: 0.02 (20ms).")
    parser.add_argument("--n_folds",      type=int,   default=5)
    parser.add_argument("--test_size",    type=float, default=0.2)
    parser.add_argument("--seed",         type=int,   default=42)
 
    # Skip flags for incremental runs
    parser.add_argument("--skip_convert", action="store_true", help="Skip M4A→WAV conversion for files whose WAV already exists.")
    parser.add_argument("--skip_labels",  action="store_true", help="Skip label generation for files whose .npy already exists.")
 
    return parser.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)
    
    # Resolve and create output directories
    sensitive_dir = Path(args.sensitive_dir)
    wav_dir = Path(args.wav_dir)
    label_dir = Path(args.label_dir)
    manifest_dir = Path(args.manifest_dir)
    learner_csv = Path(args.learner_csv)
    split_record = Path(args.split_record)
    
    for d in [wav_dir, label_dir, manifest_dir]:
        d.mkdir(parents=True, exist_ok=True)
        
    # 1. M4A -> WAV
    converted_files = run_conversion(sensitive_dir, wav_dir, skip=args.skip_convert)
 
    # 2. Generate frame-level labels
    generate_labels(
        converted_files = converted_files,
        label_dir = label_dir,
        frame_hop = args.frame_hop,
        sample_rate = args.sample_rate,
        skip = args.skip_labels,
    )
 
    # 3. Metadata df
    df_meta = build_metadata(converted_files, label_dir)
    if df_meta.empty:
        raise RuntimeError("No labeled audio files found. Check conversion and label generation.")
 
    # 4. Disability dataset laod, splitting
    df_classes = load_disability_labels(learner_csv)
    df_merged = merge_metadata(df_meta, df_classes)
    if df_merged.empty:
        raise RuntimeError("No files remaining after merge. Check LRN alignment between audio and CSV.")
 
    df_trainval, df_test, fold_splits, df_tv_lrn, skf = make_splits(
        df_merged = df_merged,
        test_size = args.test_size,
        n_folds = args.n_folds,
        seed = args.seed,
    )
 
    # 5. Save .json
    test_lrns = df_test["lrn"].unique()
    trainval_lrns = df_trainval["lrn"].unique()
    save_split_record(split_record, test_lrns, trainval_lrns, df_tv_lrn, skf)
 
    # 6. NeMo manifests
    write_manifests(fold_splits, manifest_dir, df_test)
 
    print(f"\n{'='*60}")
    print(f"Data preparation complete.")
    print(f"WAVs: {wav_dir}")
    print(f"Labels: {label_dir}")
    print(f"Manifests: {manifest_dir}")
    print(f"Split record: {split_record}")
    print(f"\nNext step: python train.py --manifest_dir {manifest_dir} ...")
    print(f"{'='*60}")
    
if __name__ == "__main__":
    main()

 

