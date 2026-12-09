"""
A starting file containing config, constants, and helpers for training the Wav2vec2/XLSR-53 model.
Imported by both prepare_data_wav2vec2.py (Part 1: dataset caching) and train_wav2vec2.py (Part 2: GPU training).
 
Some notes:
  * Single checkpoint, not three. 
    "Khalsuu/filipino-wav2vec2-l-xls-r-300m-official" -- a wav2vec2-XLS-R-300m already fine-tuned on Filipino speech.

  * Feature extraction is raw waveform (Wav2Vec2FeatureExtractor -> input_values), same as MMS, but do_normalize=True + return_attention_mask=True.
    XLSR-based models (layer-norm feature extractor) expect zero-mean/unit-variance input + an attention mask, unlike wav2vec2-base.
"""

import os
import re
import gc
import json
import random
import subprocess
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Union

import numpy as np
import pandas as pd
import torch
import librosa
from tqdm import tqdm

# ---------------------------------------------------------------------------
# 0. Config
# ---------------------------------------------------------------------------
ROOT = None # Replace
SENSITIVE_DIR = ROOT / 'data' / 'sensitive'
WAV_DIR = ROOT / 'data' / 'processed' / 'wav'
LEARNER_CSV = ROOT / 'data' / 'silver' / 'Overall_Learner_Data.csv'
CSV_LRN_COL = "lrn_idx"
SENSITIVE_ANCHOR_FOLDER = "sensitive"
PATH_LEVELS_AFTER_ANCHOR = ["region", "district", "municipality", "school_id", "lrn_idx"]
SUFFIX = "-transcription.json"
BUCKET_PREFIX = None # Replace 
TEXT_COL = "transcription_text_concat"
AUDIO_COL = "wav_path"
HF_TOKEN_PATH = None # Replace

DICTATION_TASKS = {
    ("word_dictation", 0): "bukirin",
    ("word_dictation", 1): "kaibigan",
    ("word_dictation", 2): "boses",
    ("word_dictation", 3): "maganda",
    ("word_dictation", 4): "lupa",
    ("nonword_dictation", 0): "aho",
    ("nonword_dictation", 1): "esa",
    ("nonword_dictation", 2): "ige",
    ("nonword_dictation", 3): "ori",
    ("nonword_dictation", 4): "ulu",
}

with open(HF_TOKEN_PATH, "r") as f:
    hf_token = f.read().strip()
os.environ["HF_TOKEN"] = hf_token

seed = 42
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Same as config_mms.py: CTC's backward kernel has no deterministic GPU
    # implementation, so warn_only=True.
    torch.use_deterministic_algorithms(True, warn_only=True)
    os.environ['PYTHONHASHSEED'] = str(seed)


# ---------------------------------------------------------------------------
# 1.1. Build recording_df_asr
# ---------------------------------------------------------------------------
def load_learners(learner_csv=LEARNER_CSV, lrn_col=CSV_LRN_COL):
    """Load Overall_Learner_Data.csv into a dict keyed by lrn_idx."""
    learners = {}
    with open(learner_csv, newline="") as f:
        import csv as csv_module
        reader = csv_module.DictReader(f)
        for row in reader:
            lrn_value = row.get(lrn_col, "").strip()
            if not lrn_value:
                continue
            learners[lrn_value] = row
    return learners


def find_transcription_files(sensitive_dir=SENSITIVE_DIR):
    """Find all *-transcription.json files, split by task code."""
    word_files = list(Path(sensitive_dir).rglob("*-1-3-*-transcription.json"))
    nonword_files = list(Path(sensitive_dir).rglob("*-1-4-*-transcription.json"))
    return word_files + nonword_files


def parse_transcription_file(filepath, learners, path_levels=PATH_LEVELS_AFTER_ANCHOR,
                              anchor_folder=SENSITIVE_ANCHOR_FOLDER):
    """
    Parse a single -transcription.json file into a list of segment-level row dicts
    (one dict per Student-tagged segment). Returns [] if the file should be skipped,
    along with a reason string for logging.
    """
    filepath = str(filepath)
    filename = Path(filepath).name

    if "-1-3-" in filename:
        task_label = "word_dictation"
    elif "-1-4-" in filename:
        task_label = "nonword_dictation"
    else:
        return [], "not_dictation_task"

    stem = filename.replace(SUFFIX, "")
    m = re.match(r"session_(\d+)_(\d+)-1-[34]-(\d+)", stem)
    if m is None:
        return [], "filename_parse_failed"
    session_id, recording_timestamp, item_idx = m.groups()

    parts = Path(filepath).parts
    if anchor_folder not in parts:
        return [], "path_parse_failed"
    anchor_idx = parts.index(anchor_folder)
    rel_parts = parts[anchor_idx + 1: anchor_idx + 1 + len(path_levels)]
    if len(rel_parts) < len(path_levels):
        return [], "path_parse_failed"
    path_meta = dict(zip(path_levels, rel_parts))

    lrn_idx = path_meta["lrn_idx"]
    learner_row = learners.get(lrn_idx)

    with open(filepath) as f:
        payload = json.load(f)

    audio_path = payload.get("data", {}).get("audio")
    labelstudio_id = payload.get("id")
    annotations = payload.get("annotations", [])
    if not annotations:
        return [], "no_annotations"

    latest_annotation = max(annotations, key=lambda x: x.get("updated_at", ""))
    results = latest_annotation.get("result", [])
    annotation_id = latest_annotation.get("id")
    annotation_updated_at = latest_annotation.get("updated_at")
    annotation_completed_by = latest_annotation.get("completed_by")

    segment_map = {}
    for r in results:
        seg_id = r.get("id")
        segment_map.setdefault(seg_id, {})
        value = r.get("value", {})
        if r.get("from_name") == "label":
            labels = value.get("labels", [])
            segment_map[seg_id]["speaker"] = labels[0] if labels else None
            segment_map[seg_id]["start"] = value.get("start")
            segment_map[seg_id]["end"] = value.get("end")
        elif r.get("from_name") == "transcription":
            text_list = value.get("text", [])
            segment_map[seg_id]["text"] = text_list[0] if text_list else ""

    rows = []
    for seg_idx, (seg_id, seg) in enumerate(segment_map.items()):
        speaker = seg.get("speaker")
        if speaker is None or speaker.lower() != "student":
            continue

        text = (seg.get("text") or "").strip()
        start, end = seg.get("start"), seg.get("end")
        duration = round(end - start, 4) if start is not None and end is not None else None
        is_blank = len(text) == 0

        rows.append({
            "labelstudio_id": labelstudio_id,
            "lrn_idx": lrn_idx,
            "school_id": path_meta["school_id"],

            "audio_path": audio_path,
            "transcription_json_path": filepath,

            "task_label": task_label,
            "item_idx": int(item_idx),
            "session_id": session_id,
            "recording_timestamp": recording_timestamp,

            "annotation_id": annotation_id,
            "annotation_updated_at": annotation_updated_at,
            "annotation_completed_by": annotation_completed_by,

            "segment_id": seg_id,
            "segment_idx_in_file": seg_idx,
            "segment_start": start,
            "segment_end": end,
            "segment_duration_sec": duration,

            "transcription_text": text,
            "is_blank": is_blank,
        })

    return rows, "ok"


def build_segment_rows(transcription_files, learners):
    """Run parse_transcription_file over all files, with logging counters."""
    all_rows = []
    skip_counts = {}

    for filepath in transcription_files:
        rows, status = parse_transcription_file(filepath, learners)
        if status != "ok":
            skip_counts[status] = skip_counts.get(status, 0) + 1
            continue
        all_rows.extend(rows)

    print(f"Files processed: {len(transcription_files)}")
    for reason, count in skip_counts.items():
        print(f"  Skipped ({reason}): {count}")
    print(f"Student segments extracted: {len(all_rows)}")

    return all_rows


def build_segment_df(segment_rows, root=ROOT, bucket_prefix=BUCKET_PREFIX):
    """Build segment_df from parsed row dicts, resolving audio_path to a local Path."""
    segment_df = pd.DataFrame(segment_rows)

    segment_df["audio_path"] = (
        segment_df["audio_path"]
        .str.replace(bucket_prefix, "", regex=False)
        .apply(lambda p: Path(root) / "data" / p.lstrip("/"))
    )

    segment_df["item_idx"] = pd.to_numeric(segment_df["item_idx"], errors="coerce")
    return segment_df


def attach_target_words(segment_df, dictation_tasks=DICTATION_TASKS):
    """Merge in the target_word for each (task_label, item_idx) pair."""
    dictation_kw = pd.DataFrame([
        {"task_label": k[0], "item_idx": k[1], "target_word": v}
        for k, v in dictation_tasks.items()
    ])
    return segment_df.merge(dictation_kw, on=["task_label", "item_idx"], how="left")


def concat_segments(group):
    """Concatenate a recording's segment transcriptions in temporal order,
    joined with a single space regardless of pause duration."""
    group_sorted = group.sort_values("segment_idx_in_file")
    texts = group_sorted["transcription_text"].tolist()
    full_text = " ".join(t for t in texts if t != "")

    return pd.Series({
        "transcription_text_concat": full_text,
        "n_recording_segments": len(group_sorted),
        "all_segments_blank": group_sorted["is_blank"].all(),
        "total_duration_sec": group_sorted["segment_duration_sec"].sum(),
    })


def build_recording_df_ASR(segment_df):
    """Build the minimal recording-level table needed for fine-tuning:
    one row per recording, with concatenated transcript + audio path + target word."""
    segment_kw_df = attach_target_words(segment_df)

    recording_df_asr = (
        segment_kw_df.groupby(
            ["transcription_json_path", "lrn_idx", "school_id",
             "task_label", "item_idx", "target_word"],
            dropna=False, as_index=False)
        .apply(concat_segments, include_groups=False)
    )

    recording_df_asr["is_blank"] = recording_df_asr["all_segments_blank"]
    recording_df_asr = recording_df_asr.drop(columns=["all_segments_blank"])

    audio_lookup = segment_kw_df.drop_duplicates("transcription_json_path")[
        ["transcription_json_path", "audio_path"]
    ]
    recording_df_asr = recording_df_asr.merge(audio_lookup, on="transcription_json_path", how="left")

    return recording_df_asr


# ---------------------------------------------------------------------------
# 1.1b Audio conversion + validation
# ---------------------------------------------------------------------------
def convert_wav(input_path, output_path):
    """Convert a single .m4a to 16kHz mono PCM WAV via ffmpeg."""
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


def name_wav(m4a_path):
    parts = Path(m4a_path).parts
    lrn_folder = parts[-2]
    school_folder = parts[-3]
    city_folder = parts[-4]
    district_folder = parts[-5]
    return f'{district_folder}-{city_folder}-{school_folder}-{lrn_folder}-{Path(m4a_path).stem}.wav'


def m4a_to_wav(recording_df_asr, wav_dir=WAV_DIR, audio_path_col="audio_path"):
    """
    Convert only the .m4a files referenced in recording_df_asr to 16kHz mono WAV,
    skipping files already converted. Returns recording_df_asr with a new
    'wav_path' column pointing to the converted file.
    """
    wav_dir = Path(wav_dir)
    wav_dir.mkdir(parents=True, exist_ok=True)

    wav_paths = []
    n_converted = 0
    n_skipped_exists = 0
    n_failed = 0

    for m4a_path in recording_df_asr[audio_path_col]:
        m4a_path = Path(m4a_path)
        wav_filename = name_wav(m4a_path)
        output_path = wav_dir / wav_filename

        if output_path.exists():
            n_skipped_exists += 1
        else:
            try:
                convert_wav(m4a_path, output_path)
                n_converted += 1
            except subprocess.CalledProcessError:
                print(f"FAILED: {m4a_path}")
                output_path = None
                n_failed += 1

        wav_paths.append(str(output_path) if output_path else None)

    recording_df_asr = recording_df_asr.copy()
    recording_df_asr["wav_path"] = wav_paths

    print(f"Converted: {n_converted}")
    print(f"Already existed (skipped): {n_skipped_exists}")
    print(f"Failed: {n_failed}")
    print(f"Total: {len(recording_df_asr)}")

    return recording_df_asr


def validate_audio_files(df, audio_col=AUDIO_COL):
    """Try decoding every audio file once. Returns list of (path, error) for failures."""
    bad_files = []
    for path in tqdm(df[audio_col].astype(str).unique(), desc="Validating audio"):
        try:
            y, sr = librosa.load(path, sr=16000, mono=True)
            if y.size == 0:
                bad_files.append((path, "empty audio (zero samples)"))
        except Exception as e:
            bad_files.append((path, str(e)))
    return bad_files


def build_recording_df_asr_pipeline():
    """Full Section 1 pipeline: raw transcription JSONs -> validated recording_df_asr."""
    learners = load_learners()
    transcription_files = find_transcription_files()
    segment_rows = build_segment_rows(transcription_files, learners)

    segment_df = build_segment_df(segment_rows)
    recording_df_asr = build_recording_df_ASR(segment_df)

    print()
    print(f"Total recordings: {len(recording_df_asr)}")
    print(f"Blank recordings: {recording_df_asr['is_blank'].sum()}")

    recording_df_asr = m4a_to_wav(recording_df_asr)

    bad_files = validate_audio_files(recording_df_asr)
    print(f"Checked {recording_df_asr[AUDIO_COL].astype(str).nunique()} unique files")
    print(f"Failures: {len(bad_files)}")
    for path, err in bad_files[:20]:
        print(f"  {path}: {err}")

    return recording_df_asr


# ---------------------------------------------------------------------------
# 1.2. Train+Val-Test split / fold construction
# ---------------------------------------------------------------------------
def load_split_record(root=ROOT):
    split_path = root / "data" / "processed" / "split_record.json"
    with open(split_path, "r") as f:
        split_record = json.load(f)
    return split_record


def build_fold_splits(recording_df_asr, root=ROOT):
    """Attach disability labels, filter to trainval LRNs, and build the list
    of (df_fold_train, df_fold_val) pairs -- identical logic/output to the
    Whisper sweep's fold construction, so folds/LRNs match exactly."""
    split_record = load_split_record(root)
    test_lrns = split_record["test_lrns"]
    trainval_lrns = split_record["trainval_lrns"]
    folds = split_record["folds"]
    print(f"Loaded split_record.json")
    print(f"Train+Val LRNs: {len(trainval_lrns)} | Test LRNs: {len(test_lrns)} | Folds: {len(folds)}")

    df_classes = pd.read_csv(root / 'data' / 'silver' / 'Overall_Learner_Data.csv')
    df_classes.dropna(inplace=True)
    df_classes["Learning Disability"] = df_classes["disabilities"].apply(
        lambda x: True if "Learning Disability" in x else False)
    df_classes["Speech/Language Disorder"] = df_classes["disabilities"].apply(
        lambda x: True if "Speech/Language Disorder" in x else False)
    df_classes["disability_label"] = df_classes.apply(
        lambda x: 1 if x["Learning Disability"] and x["Speech/Language Disorder"]
        else 1 if x["Learning Disability"]
        else 2 if x["Speech/Language Disorder"]
        else 0,
        axis=1
    )

    df_meta_labeled = recording_df_asr.merge(df_classes[["lrn_idx", "disability_label"]], on="lrn_idx", how="inner")
    df_meta_labeled = df_meta_labeled[~df_meta_labeled["is_blank"] == True]

    lrns_in_asr = set(df_meta_labeled["lrn_idx"].unique())
    not_in_test = set(test_lrns) - lrns_in_asr
    not_in_trainval = set(trainval_lrns) - lrns_in_asr
    print(f"LRNs in split_record but missing from ASR data:")
    print(f"> Test: {not_in_test}")
    print(f"> Trainval: {not_in_trainval}")

    df_test = df_meta_labeled[df_meta_labeled["lrn_idx"].isin(test_lrns)].reset_index(drop=True)
    df_trainval = df_meta_labeled[df_meta_labeled["lrn_idx"].isin(trainval_lrns)].reset_index(drop=True)

    print(f"\nTrain+Val files: {len(df_trainval)} | Test files: {len(df_test)}")
    print(f"Train+Val LRNs present: {df_trainval['lrn_idx'].nunique()} / {len(trainval_lrns)}")
    print(f"Test LRNs present: {df_test['lrn_idx'].nunique()} / {len(test_lrns)}")

    fold_splits = []
    for fold_idx, fold in enumerate(folds):
        fold_train_lrns = fold["train_lrns"]
        fold_val_lrns = fold["val_lrns"]

        df_fold_train = df_trainval[df_trainval["lrn_idx"].isin(fold_train_lrns)].reset_index(drop=True)
        df_fold_val = df_trainval[df_trainval["lrn_idx"].isin(fold_val_lrns)].reset_index(drop=True)
        fold_splits.append((df_fold_train, df_fold_val))

        print(f"Fold {fold_idx+1}: TRAIN = {len(df_fold_train)} files "
              f"({df_fold_train['lrn_idx'].nunique()} / {len(fold_train_lrns)} LRNs) | "
              f"VAL = {len(df_fold_val)} files "
              f"({df_fold_val['lrn_idx'].nunique()} / {len(fold_val_lrns)} LRNs)")

    return fold_splits, df_test


# ---------------------------------------------------------------------------
# 2. wav2vec2-XLSR: fixed checkpoint + learning-rate sweep configs
# ---------------------------------------------------------------------------
WAV2VEC2_CHECKPOINT = "Khalsuu/filipino-wav2vec2-l-xls-r-300m-official"
N_FOLDS = 5
SEARCH_EPOCHS = 20        # same as the notebook's validated run
EARLY_STOP_PATIENCE = 5
LR_SCHEDULER_TYPE = "linear"
WARMUP_STEPS = 50
WEIGHT_DECAY = 0.0

_COMMON_WAV2VEC2_CFG = {
    "checkpoint": WAV2VEC2_CHECKPOINT,
    "batch_size": 4,
    "grad_accum": 4,
    "gradient_checkpointing": True,
    "precision": "bf16",
    "optim": "adamw_bnb_8bit",
    "freeze_feature_encoder": False,
}
 
WAV2VEC2_LR_SWEEP = {
    # "wav2vec2-xlsr-lr5e-5": {**_COMMON_WAV2VEC2_CFG, "learning_rate": 5e-5},
    # "wav2vec2-xlsr-lr1e-4": {**_COMMON_WAV2VEC2_CFG, "learning_rate": 1e-4},
    # "wav2vec2-xlsr-lr3e-4": {**_COMMON_WAV2VEC2_CFG, "learning_rate": 3e-4}, 
    "wav2vec2-xlsr-lr1e-5": {**_COMMON_WAV2VEC2_CFG, "learning_rate": 1e-5},  
    # "wav2vec2-xlsr-lr2e-5": {**_COMMON_WAV2VEC2_CFG, "learning_rate": 2e-5},
}

# ---------------------------------------------------------------------------
# 3. Text normalization
# ---------------------------------------------------------------------------
_ALLOWED_CHARS_RE = re.compile(r"[^a-z\u00f1' ]")
 
def normalize_text_mms(text):
    text = (text or "").lower().strip()
    text = _ALLOWED_CHARS_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ---------------------------------------------------------------------------
# 4. Dataset construction + raw-waveform feature extraction
# ---------------------------------------------------------------------------
def df_to_hf_dataset_wav2vec2(df, drop_blank=True, n=None):
    """Full-fold dataset builder (no sampling by default)."""
    from datasets import Dataset
    d = df.copy()
    if drop_blank and "is_blank" in d.columns:
        d = d[~d["is_blank"]].reset_index(drop=True)
    if n is not None:
        d = d.sample(n=min(n, len(d)), random_state=seed).reset_index(drop=True)
    d["text_norm"] = d[TEXT_COL].apply(normalize_text_mms)
    d = d[[AUDIO_COL, "text_norm"]].rename(columns={AUDIO_COL: "audio_path", "text_norm": "text"})
    d["audio_path"] = d["audio_path"].astype(str)
    return Dataset.from_pandas(d, preserve_index=False)


def prepare_example_wav2vec2(batch, processor):
    y, sr = librosa.load(batch["audio_path"], sr=16000, mono=True)
    inputs = processor.feature_extractor(y, sampling_rate=sr, return_attention_mask=True)
    batch["input_values"] = inputs.input_values[0]
    batch["labels"] = processor.tokenizer(batch["text"]).input_ids
    return batch
 
 
def make_processor_wav2vec2(checkpoint=WAV2VEC2_CHECKPOINT):
    """Loads the checkpoint's OWN processor (tokenizer + feature extractor).
    Unlike the raw-xlsr-53 path, there is no vocab-building step here --
    Khalsuu's checkpoint already ships a working vocab.json fit to Filipino."""
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(checkpoint)
 
 
def check_vocab_coverage(processor, fold_splits):
    """
    Prints any characters your normalized transcripts contain that this
    checkpoint's tokenizer vocab doesn't have.
    """
    tok_vocab = set(processor.tokenizer.get_vocab().keys())
 
    all_texts = []
    for df_train, df_val in fold_splits:
        all_texts += df_train[TEXT_COL].apply(normalize_text_mms).tolist()
        all_texts += df_val[TEXT_COL].apply(normalize_text_mms).tolist()
 
    corpus_chars = set(" ".join(t for t in all_texts if t).replace(" ", ""))
    missing = corpus_chars - tok_vocab
 
    print(f"Tokenizer vocab ({len(tok_vocab)} tokens): {sorted(tok_vocab)}")
    print(f"Corpus characters NOT in tokenizer vocab: {missing or 'none'}")
    return missing
 
 
def check_tokenizer_roundtrip(processor, sample_text):
    normalized = normalize_text_mms(sample_text)
    reencoded_ids = processor.tokenizer(normalized).input_ids
    roundtrip = processor.tokenizer.batch_decode([reencoded_ids], group_tokens=False)[0]
    ok = roundtrip.replace(" ", "") == normalized.replace(" ", "")
    if not ok:
        print(f"[WARNING] tokenizer roundtrip mismatch!\n  normalized: {normalized!r}\n  roundtrip:  {roundtrip!r}")
    return ok
 
 
# ---------------------------------------------------------------------------
# 5. CTC data collator
# ---------------------------------------------------------------------------
@dataclass
class DataCollatorCTCWithPadding:
    processor: Any
 
    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_values": f["input_values"]} for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]
 
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
 
        batch["labels"] = labels
        return batch
 
def make_data_collator_wav2vec2(processor):
    return DataCollatorCTCWithPadding(processor=processor)
 
# ---------------------------------------------------------------------------
# 6. Fold caching -- ONE cache total, not one per sweep point
# ---------------------------------------------------------------------------
WAV2VEC2_FOLD_CACHE_ROOT = ROOT / "models" / "wav2vec2-xlsr-sweep" / "fold_cache"
WAV2VEC2_FOLD_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
 
 
def wav2vec2_fold_cache_path(fold_idx):
    return WAV2VEC2_FOLD_CACHE_ROOT / f"fold{fold_idx}"
 
 
def wav2vec2_fold_cached(fold_idx):
    p = wav2vec2_fold_cache_path(fold_idx)
    return (p / "dataset_dict.json").exists()
 
 
def prebuild_wav2vec2_to_disk(fold_splits, processor, num_proc=1):
    """
    Build + cache all N_FOLDS datasets once, to disk. 
    """
    from datasets import DatasetDict
 
    for fold_idx in range(len(fold_splits)):
        if wav2vec2_fold_cached(fold_idx):
            print(f"[SKIP] fold {fold_idx} already cached on disk")
            continue
 
        print(f"[BUILDING] fold {fold_idx}")
        df_fold_train, df_fold_val = fold_splits[fold_idx]
        ds_train = df_to_hf_dataset_wav2vec2(df_fold_train)
        ds_val = df_to_hf_dataset_wav2vec2(df_fold_val)
 
        ds_train = ds_train.map(
            prepare_example_wav2vec2, fn_kwargs={"processor": processor},
            remove_columns=ds_train.column_names, num_proc=num_proc,
            load_from_cache_file=False, writer_batch_size=100,
        )
        ds_val = ds_val.map(
            prepare_example_wav2vec2, fn_kwargs={"processor": processor},
            remove_columns=ds_val.column_names, num_proc=num_proc,
            load_from_cache_file=False, writer_batch_size=100,
        )
 
        out_path = wav2vec2_fold_cache_path(fold_idx)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        DatasetDict({"train": ds_train, "validation": ds_val}).save_to_disk(out_path)
 
        del ds_train, ds_val
        gc.collect()
 
def load_wav2vec2_fold_datasets(fold_idx):
    """Thin, fast load -- just maps the Arrow files already on disk. Used by train_wav2vec2.py."""
    from datasets import DatasetDict
    return DatasetDict.load_from_disk(wav2vec2_fold_cache_path(fold_idx))
 









