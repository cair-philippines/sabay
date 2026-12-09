"""
Shared utilities for the `speaker-diarization-classification (Appendix C)`
pipelines: `xgboost/`, `pyannote/`, `sortformer/faiss-cls/`, and
`sortformer/wav2vec2-cls/`. (`marblenet/` is self-contained and does not use
this file.)

Consolidates the reproducibility setup, canonical fold splitting, ground-truth
framing, and model-registry loading that were duplicated near-verbatim across
each pipeline's `preparations.py` / `train.py` / `eval.py` / `infer.py`.

This file previously existed as three separate, incompatible copies (one each
for xgboost/pyannote, the Sortformer+FAISS head, and the Sortformer+Wav2Vec2
head) before being consolidated here. `load_model_registry()` auto-detects
which Sortformer classification head a given registry directory belongs to
(see its docstring); everything else is a plain, shared function.

Heavy dependencies (torch, nemo, transformers, faiss, librosa, noisereduce,
pyloudnorm, mlflow) are imported lazily inside the functions that need them
rather than at module level, so importing this module (or any script built on
it) never triggers loading a model as a side effect -- callers decide when
that happens.
"""
import json
import os
import random
from dataclasses import dataclass
from glob import glob
from typing import Any

import numpy as np
import pandas as pd

SEED = 42
SAMPLING_RATE = 16000
MIN_DURATION = 0.025  # shortest speech segment (s) worth embedding/classifying
DEFAULT_EMBEDDING_MODEL_NAME = "titanet_large"  # FAISS head's speaker-embedding model
MODEL_REGISTRY_DIR = "../../model_registry/speaker_classification"
LEARNER_DATA_CSV = "../../data/silver/Overall_Learner_Data.csv"


def set_seed(seed: int = SEED) -> None:
    """Forces deterministic behavior across python/numpy/torch/lightning/torchaudio."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
    except ImportError:
        pass

    try:
        import torchaudio

        if not hasattr(torchaudio, "list_audio_backends"):
            torchaudio.list_audio_backends = lambda: [""]  # type: ignore
    except ImportError:
        pass

    try:
        import lightning.pytorch as pl

        pl.seed_everything(seed, workers=True)
    except ImportError:
        pass


def get_y_true_by_frame(label_json_path: str, audio_path: str, frame_size_ms: int) -> np.ndarray:
    """
    Builds a frame-level binary ground-truth array (1 = student/learner
    speaking) for one file, from its Label Studio JSON annotation.

    Args:
        label_json_path: Path to the file's Label Studio JSON annotation.
        audio_path: Path to the corresponding audio file.
        frame_size_ms: Frame size, in milliseconds.

    Returns:
        Frame-level binary array of length ceil(audio_duration_ms / frame_size_ms).
    """
    import librosa

    with open(label_json_path, "r") as f:
        json_file = json.load(f)

    audio_length_ms = librosa.get_duration(path=audio_path) * 1000
    frames = int(np.ceil(audio_length_ms / frame_size_ms))
    y_true = np.zeros(frames, dtype=int)

    for result in json_file["result"]:
        if result["from_name"] == "label" and "Student" in result["value"]["labels"][0]:
            start_frame = max(0, int(np.floor(result["value"]["start"] * 1000 / frame_size_ms)))
            end_frame = min(frames, int(np.ceil(result["value"]["end"] * 1000 / frame_size_ms)))
            y_true[start_frame:end_frame] = 1
    return y_true


# ---------------------------------------------------------------------------
# Shared audio preprocessing (xgboost/, pyannote/)
# ---------------------------------------------------------------------------
def preprocess_audio(filepath_or_audio, sr=None, is_file=False):
    """
    Standard preprocessing: noise reduction + EBU loudness normalization
    (-23.0 LUFS).

    Args:
        filepath_or_audio: A filepath to load (if `is_file`) or a raw audio array.
        sr: Sampling rate (ignored if `is_file`, since it's read from the file).
        is_file: True if `filepath_or_audio` is a path to load from disk.

    Returns:
        (y_normalized, sr)
    """
    import librosa
    import noisereduce as nr
    import pyloudnorm as pyln

    if is_file:
        y, sr = librosa.load(filepath_or_audio, sr=16000)
    else:
        y, sr = filepath_or_audio, sr

    y_noise_reduced = nr.reduce_noise(y=y, sr=sr)
    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(y_noise_reduced)
    y_norm = pyln.normalize.loudness(y_noise_reduced, loudness, -23.0)
    return y_norm, sr


# ---------------------------------------------------------------------------
# Canonical fold splitting (xgboost/, pyannote/)
# ---------------------------------------------------------------------------
def prepare_folds(csv_path: str = LEARNER_DATA_CSV, seed: int = SEED, n_splits: int = 5):
    """
    Builds the canonical 80/20 train-val/test split (stratified on a
    combined learning-disability/speech-language-disorder label), then a
    Stratified K-Fold split of the train-val portion.

    Args:
        csv_path: Path to the overall learner metadata CSV.
        seed: Random seed for both splits.
        n_splits: Number of stratified folds.

    Returns:
        training_folds, val_folds: lists of (X, y) tuples, one per fold.
        X_test, y_test: held-out test set (features, labels).
    """
    from sklearn.model_selection import StratifiedKFold, train_test_split

    df_classes = pd.read_csv(csv_path)
    df_classes.dropna(inplace=True)
    df_classes["Learning Disability"] = df_classes["disabilities"].apply(lambda x: "Learning Disability" in x)
    df_classes["Speech/Language Disorder"] = df_classes["disabilities"].apply(
        lambda x: "Speech/Language Disorder" in x
    )

    X = df_classes.iloc[:, 1:12]
    y = df_classes.apply(
        lambda x: 1
        if x["Learning Disability"] and x["Speech/Language Disorder"]
        else 1
        if x["Learning Disability"]
        else 2
        if x["Speech/Language Disorder"]
        else 0,
        axis=1,
    )

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    training_folds, val_folds = [], []
    for train_index, val_index in skf.split(X_trainval, y_trainval):
        training_folds.append((X_trainval.iloc[train_index], y_trainval.iloc[train_index]))
        val_folds.append((X_trainval.iloc[val_index], y_trainval.iloc[val_index]))

    return training_folds, val_folds, X_test, y_test


def _resolve_filepaths(X_fold: pd.DataFrame) -> list:
    """Resolves a fold's `new_path` directories into concrete (audio_path, json_path) pairs."""
    import glob as glob_module

    fold_json_audio_list = []
    for folder_path in X_fold["new_path"]:
        audio_paths = sorted(glob_module.glob(folder_path + "/*.wav"))
        json_paths = sorted(glob_module.glob(folder_path + "/*.json"))
        fold_json_audio_list.extend(zip(audio_paths, json_paths))
    return fold_json_audio_list


def get_filepaths_per_fold(training_folds: list, val_folds: list, X_test: pd.DataFrame, y_test: pd.Series):
    """
    Resolves each fold's dataframe rows (`new_path` directories) into
    concrete (audio_path, json_path) pairs on disk.

    Args:
        training_folds, val_folds: lists of (X, y) tuples, from `prepare_folds`.
        X_test, y_test: held-out test set, from `prepare_folds`.

    Returns:
        filepaths_per_training_fold, filepaths_per_val_fold: lists of
            (audio_path, json_path) lists, one per fold.
        filepaths_per_test_fold: single-element list containing the test
            set's (audio_path, json_path) list.
    """
    filepaths_per_training_fold = [_resolve_filepaths(fold[0]) for fold in training_folds]
    filepaths_per_val_fold = [_resolve_filepaths(fold[0]) for fold in val_folds]
    filepaths_per_test_fold = [_resolve_filepaths(X_test)]
    return filepaths_per_training_fold, filepaths_per_val_fold, filepaths_per_test_fold


# ---------------------------------------------------------------------------
# Shared evaluation helpers (xgboost/eval.py, pyannote/eval.py)
# ---------------------------------------------------------------------------
def get_best_threshold_and_metrics(y_true, y_pred, beta: float = 1.0):
    """
    Finds the classification threshold that maximizes the F-beta score.

    Returns:
        (best_threshold, best_precision, best_recall, best_fbeta)
    """
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y_true, y_pred)
    fbeta_scores = (1 + beta**2) * ((precision * recall) / ((beta**2 * precision) + recall + 1e-12))
    best_idx = int(np.nanargmax(fbeta_scores[:-1]))  # last precision/recall point has no matching threshold
    return thresholds[best_idx], precision[best_idx], recall[best_idx], fbeta_scores[best_idx]


def plot_pr_auc(y_true, y_score, learner_label: int = 1, save_path: str = None) -> None:
    """
    Plots (and optionally saves) the Precision-Recall curve for the
    learner/student class.

    Args:
        y_true: Ground-truth binary labels.
        y_score: Predicted probabilities/scores.
        learner_label: The positive ("student"/"learner") class label.
        save_path: If given, saves the figure to this path.
    """
    import matplotlib.pyplot as plt
    from sklearn.metrics import PrecisionRecallDisplay, precision_recall_curve

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    precision, recall, _ = precision_recall_curve(y_true, y_score, pos_label=learner_label)

    disp = PrecisionRecallDisplay(precision=precision, recall=recall)
    disp.plot()
    if save_path:
        plt.savefig(save_path)
    plt.close()


# ---------------------------------------------------------------------------
# FAISS classification head (sortformer/faiss-cls/)
# ---------------------------------------------------------------------------
def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL_NAME, device: str = "cuda"):
    """Loads a pretrained NeMo speaker-embedding model onto `device`."""
    from nemo.collections.asr.models import EncDecSpeakerLabelModel

    model = EncDecSpeakerLabelModel.from_pretrained(model_name)
    model = model.to(device)
    model.eval()
    return model


def embed_segment(y_segment: np.ndarray, embedding_model, sr: int = SAMPLING_RATE, device: str = "cuda") -> np.ndarray:
    """
    Extracts a single speaker embedding for a raw audio segment array by
    writing it to a temporary wav file (NeMo's embedding extraction expects
    a filepath, not an in-memory array).
    """
    import tempfile

    import soundfile as sf
    import torch

    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp_file:
        sf.write(tmp_file.name, y_segment, sr)
        with torch.no_grad():
            embedding = embedding_model.get_embedding(tmp_file.name)
    return embedding.squeeze().cpu().numpy()


def build_faiss_index(embeddings: np.ndarray):
    """Builds a cosine-similarity FAISS index (L2-normalized inner product) from a bank of embeddings."""
    import faiss

    xb = embeddings.astype(np.float32).copy()
    faiss.normalize_L2(xb)
    index = faiss.IndexFlatIP(xb.shape[1])
    index.add(xb)
    return index


def classify_segment_faiss(y_segment: np.ndarray, embedding_model, faiss_index, bank_labels: np.ndarray,
                            k: int, sr: int = SAMPLING_RATE, device: str = "cuda") -> float:
    """
    Embeds one audio segment and returns the fraction of its k nearest FAISS
    neighbors labeled "student" -- i.e. a student-vs-teacher probability.
    """
    import faiss

    embedding = embed_segment(y_segment, embedding_model, sr=sr, device=device)
    embedding = embedding.reshape(1, -1).astype(np.float32)
    faiss.normalize_L2(embedding)
    _, neighbor_idx = faiss_index.search(embedding, k)
    return float(bank_labels[neighbor_idx].reshape(-1).mean())


# ---------------------------------------------------------------------------
# Wav2Vec2 classification head (sortformer/wav2vec2-cls/)
# ---------------------------------------------------------------------------
def classify_segment_wav2vec2(y_segment: np.ndarray, feature_extractor, model,
                               sr: int = SAMPLING_RATE, device: str = "cuda") -> float:
    """
    Classifies a single raw audio segment as student-vs-teacher, returning
    the softmax probability of the "student" class.
    """
    import torch
    from torch.nn.functional import softmax

    inputs = feature_extractor(y_segment, sampling_rate=sr, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs.to(device)).logits[0].cpu()
    return softmax(logits, dim=-1)[model.config.label2id["student"]].item()


# ---------------------------------------------------------------------------
# Shared model registry (both Sortformer heads)
# ---------------------------------------------------------------------------
@dataclass
class ModelRegistry:
    """
    Bundle of every saved artifact needed to run a trained Sortformer
    pipeline. Populated by `load_model_registry`, which fills in only the
    fields relevant to whichever classification head the registry directory
    was built for -- check `classifier_type` ("faiss" or "wav2vec2") if you
    need to branch on it explicitly.
    """
    sortformer_checkpoint_path: str
    postprocessing_yaml: str
    postprocessing_name: str
    threshold: float
    params: dict
    classifier_type: str

    # FAISS head only (classifier_type == "faiss")
    faiss_index: Any = None
    bank_labels: Any = None
    embedding_model: Any = None
    k: int = None

    # Wav2Vec2 head only (classifier_type == "wav2vec2")
    feature_extractor: Any = None
    classifier_model: Any = None


def load_model_registry(registry_dir: str = MODEL_REGISTRY_DIR, device: str = "cuda") -> ModelRegistry:
    """
    Loads every saved artifact needed to run the pipeline (Sortformer
    checkpoint path, classifier artifacts, best threshold/params) into one
    bundle, auto-detecting which classification head `registry_dir` belongs
    to from its `model_params.json` (`"faiss_k"` -> FAISS head,
    `"wav2vec2_learning_rate"` -> Wav2Vec2 head).

    This is a function, not module-level globals, so importing `eval.py` or
    `infer.py` never triggers loading multi-GB models as a side effect --
    callers load the registry explicitly (typically once, from `main()`).

    Args:
        registry_dir: Model registry directory (see each head's `train.py`'s
            `save_best_model_and_metrics_to_registry`). Each classification
            head should be given its own registry directory.
        device: Device to load the classifier/embedding model onto.

    Returns:
        Populated `ModelRegistry`.

    Raises:
        FileNotFoundError: If no Sortformer checkpoint is found.
        ValueError: If `model_params.json` matches neither known classification head.
    """
    with open(os.path.join(registry_dir, "model_threshold.json"), "r") as f:
        threshold = json.load(f)["binary_threshold"]
    with open(os.path.join(registry_dir, "model_params.json"), "r") as f:
        params = json.load(f)

    sortformer_ckpts = glob(os.path.join(registry_dir, "sortformer", "*.ckpt"))
    if not sortformer_ckpts:
        raise FileNotFoundError(f"No Sortformer checkpoint found under {registry_dir}/sortformer/")

    common_kwargs = dict(
        sortformer_checkpoint_path=sortformer_ckpts[0],
        postprocessing_yaml=os.path.join(registry_dir, "sortformer", "sortformer_diar_4spk-v1_dihard3-dev.yaml"),
        postprocessing_name="dihard",
        threshold=threshold,
        params=params,
    )

    if "faiss_k" in params:
        import faiss

        faiss_index = faiss.read_index(os.path.join(registry_dir, "faiss", "index.faiss"))
        bank_labels = np.load(os.path.join(registry_dir, "faiss", "labels.npy"))
        embedding_model = get_embedding_model(params["embedding_model_name"], device=device)

        return ModelRegistry(
            **common_kwargs,
            classifier_type="faiss",
            faiss_index=faiss_index,
            bank_labels=bank_labels,
            embedding_model=embedding_model,
            k=params["faiss_k"],
        )

    if "wav2vec2_learning_rate" in params:
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification

        wav2vec2_dir = os.path.join(registry_dir, "wav2vec2")
        feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(wav2vec2_dir, local_files_only=True)
        classifier_model = Wav2Vec2ForSequenceClassification.from_pretrained(wav2vec2_dir, local_files_only=True)
        classifier_model = classifier_model.to(device)
        classifier_model.eval()

        return ModelRegistry(
            **common_kwargs,
            classifier_type="wav2vec2",
            feature_extractor=feature_extractor,
            classifier_model=classifier_model,
        )

    raise ValueError(
        f"Could not determine classification head from {registry_dir}/model_params.json -- "
        "expected either 'faiss_k' or 'wav2vec2_learning_rate' to be present."
    )
