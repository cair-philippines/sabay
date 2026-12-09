"""
[2/4]
MarbleNet Speaker Segmentation Training

- This script trains a 3-class ('silence', 'student', 'teacher') frame-level classifier using a pretrained model of MarbleNet. 
- From experiments with a 5-fold cross-validation, it was known that the best hparams are (lr=1e-4, wd=1e-4, batch_size=8).
- After training from each fold, the best checkpoint is saved, as determined by the best val Student average precision. The val-set logits from the said checkpoint are collected.

Sample run:
```
python train.py \
    --manifest_dir  data/processed/manifests \
    --label_dir     data/processed/labels \
    --checkpoint_dir models/marblenet/checkpoints \
    --logits_dir    models/marblenet/cv_logits \
    --mlflow_db     sqlite:///models/marblenet/mlflow.db \
    --run_name      best_hparam_retrain_cv
 
Optional overrides (defaults match best known hparams):
    --learning_rate 1e-4
    --weight_decay  1e-4
    --batch_size    8
    --num_epochs    50
    --freeze_epochs 3
    --patience      5
    --seed          42
    --n_folds       5
```
"""

# Preamble
import argparse
import gc
import json
import os
import random
import mlflow
import numpy as np
import torch
import torch.nn as nn
import shutil

from collections import Counter
from pathlib import Path
from sklearn.metrics import average_precision_score
from nemo.collections.asr.models import EncDecFrameClassificationModel
from nemo.utils import logging as nemo_logging
 
nemo_logging.set_verbosity(nemo_logging.ERROR)

## Constants
NUM_CLASSES = 3
LABEL_NAMES = {0: "silence", 1: "student", 2: "teacher"}
SAMPLE_RATE = 16000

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

## Utility Functions
def batch_to_device(batch, device):
    return tuple(x.to(device) if torch.is_tensor(x) else x for x in batch)

def compute_class_weights(label_paths, device):
    """
    Inverse-frequency class weights from a list of .npy label files.
    """
    all_labels = []
    
    for p in label_paths:
        all_labels.extend(np.load(p).tolist())
    
    counts = Counter(all_labels)
    total = sum(counts.values())
    weights = [total / (NUM_CLASSES * counts.get(i, 1)) for i in range(NUM_CLASSES)]
    
    print(f"Class counts: {dict(counts)}")
    print(f"Class weights: {[round(w, 4) for w in weights]}")
    return torch.tensor(weights, dtype=torch.float32).to(device)

def compute_frame_ap(y_true, y_logits):
    """
    Per-class AP + macro AP, ignoring padding frames (label == -1).
    """
    mask = y_true >= 0
    y_true = y_true[mask]
    y_logits = y_logits[mask]
    ap_scores = {}
    
    for cls in range(NUM_CLASSES):
        binary_true = (y_true == cls).astype(int)
        ap_scores[f"AP_class_{cls}"] = (average_precision_score(binary_true, y_logits[:, cls])
            if binary_true.sum() > 0
            else float("nan")
        )
    ap_scores["macro_AP"] = float(np.nanmean(list(ap_scores.values())))
    return ap_scores

def make_dataloader_config(manifest_path, batch_size, shuffle):
    cfg = {
        "manifest_filepath": str(manifest_path),
        "sample_rate": SAMPLE_RATE,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": 4,
        "pin_memory": True,
        "non_blocking": True,
        "return_sample_id": False,
    }
    if not shuffle:
        cfg["val_loss_idx"] = 0
    return cfg

## Model
# Load pretrained MarbleNet
_base_state_dict = None

def load_base_state_dict():
    global _base_state_dict
    
    if _base_state_dict is None:
        print("Loading pretrained MarbleNet weights (cached after first load)...")
        _base_state_dict = (EncDecFrameClassificationModel.from_pretrained(model_name="vad_multilingual_frame_marblenet").cpu().state_dict())
    return _base_state_dict

def build_model(class_weights, device):
    """
    Instantiate a MarbleNet model and then patch decoder layer to make it 3-class, according to our need.
    """
    base_sd = load_base_state_dict()
    model = EncDecFrameClassificationModel.from_pretrained(model_name="vad_multilingual_frame_marblenet").cpu()
    model.load_state_dict(base_sd)
    
    model.decoder.layer0 = nn.Linear(in_features=128, out_features=NUM_CLASSES, bias=True)
    model._cfg.labels = list(LABEL_NAMES.values())
    
    if class_weights is not None:
        model.loss = nn.CrossEntropyLoss(weight=class_weights, ignore_index=-1)
    return model.to(device)

def train_one_fold(
    fold_idx,
    train_manifest,
    val_manifest,
    label_paths_train,
    checkpoint_dir,
    device,
    hparams,
    fixed,
    seed):   
    """
    Train one fold. Returns (pooled_val_logits, pooled_val_labels, best_val_ap).
    Saves the best checkpoint to checkpoint_dir/fold{N}_best.pt.
    """
    set_seed(seed)
 
    class_weights = compute_class_weights(label_paths_train, device)
    model = build_model(class_weights, device)
 
    train_cfg = make_dataloader_config(train_manifest, hparams["batch_size"], shuffle=True)
    val_cfg = make_dataloader_config(val_manifest, hparams["batch_size"], shuffle=False)
    model.setup_training_data(train_data_config=train_cfg)
    model.setup_validation_data(val_data_config=val_cfg)
 
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=hparams["learning_rate"],
        weight_decay=hparams["weight_decay"],
    )
 
    best_val_ap = -np.inf
    early_stop_counter = 0
    fold_ckpt_path = checkpoint_dir / f"fold{fold_idx + 1}_best.pt"
    
    for epoch in range(fixed["num_epochs"]):
        # Encoder freezing
        if epoch < fixed["freeze_epochs"]:
            for p in model.encoder.parameters():
                p.requires_grad = False
        elif epoch == fixed["freeze_epochs"]:
            print("  [INFO] Unfreezing encoder...")
            for p in model.encoder.parameters():
                p.requires_grad = True
                
        # Training Loop
        model.train()
        optimizer.zero_grad()
        total_loss = 0.0
        batch_counter = 0
        
        for batch in model._train_dl:
            batch = batch_to_device(batch, device)
            audio, audio_len, labels, labels_len = batch
            logits = model(input_signal=audio, input_signal_length=audio_len)
            T_logits = logits.shape[1]
            B = labels.shape[0]
 
            masked_labels = torch.full((B, T_logits), fill_value=-1, dtype=torch.long, device=device)
            for i in range(B):
                valid_len = min(labels_len[i].item(), T_logits)
                masked_labels[i, :valid_len] = labels[i, :valid_len]
 
            loss = model.loss(logits.permute(0, 2, 1), masked_labels)
            (loss / fixed["accumulation_steps"]).backward()
            total_loss += loss.item()
            batch_counter += 1
 
            if batch_counter % fixed["accumulation_steps"] == 0:
                optimizer.step()
                optimizer.zero_grad()
 
        train_loss = total_loss / len(model._train_dl)
    
        # Validation Loop
        model.eval()
        val_total_loss = 0.0
        all_logits_val, all_labels_val = [], []
 
        with torch.no_grad():
            for batch in model._validation_dl:
                batch  = batch_to_device(batch, device)
                audio, audio_len, labels, labels_len = batch
                logits   = model(input_signal=audio, input_signal_length=audio_len)
                T_logits = logits.shape[1]
                B        = labels.shape[0]
 
                masked_labels = torch.full(
                    (B, T_logits), fill_value=-1, dtype=torch.long, device=device
                )
                for i in range(B):
                    valid_len = min(labels_len[i].item(), T_logits)
                    masked_labels[i, :valid_len] = labels[i, :valid_len]
 
                val_total_loss += model.loss(logits.permute(0, 2, 1), masked_labels).item()
 
                for i in range(B):
                    valid_len = min(labels_len[i].item(), T_logits)
                    all_logits_val.append(logits[i, :valid_len, :].cpu().numpy())
                    all_labels_val.append(labels[i, :valid_len].cpu().numpy())
                    
        val_loss = val_total_loss / len(model._validation_dl)
        y_logits_flat = np.concatenate(all_logits_val, axis=0)
        y_true_flat = np.concatenate(all_labels_val, axis=0)
        metrics = compute_frame_ap(y_true_flat, y_logits_flat)
        val_ap = metrics["AP_class_1"]
        
        print(
            f"Epoch {epoch + 1:3d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"AP_student={metrics['AP_class_1']:.4f}"
        )
 
        mlflow.log_metrics(
            {
                "train_loss":       train_loss,
                "val_loss":         val_loss,
                "val_AP_silence":   metrics["AP_class_0"],
                "val_AP_student":   metrics["AP_class_1"],
                "val_AP_teacher":   metrics["AP_class_2"],
                "val_macro_AP":     metrics["macro_AP"],
            },
            step=epoch,
        )
    
        # Early stopping criterion
        if val_ap > best_val_ap:
            best_val_ap = val_ap
            early_stop_counter = 0
            torch.save(model.state_dict(), fold_ckpt_path)
            print(f"[BEST] Fold {fold_idx + 1} | epoch={epoch + 1} | "
                  f"val_AP_student={val_ap:.4f} → saved to {fold_ckpt_path}")
        else:
            early_stop_counter += 1
 
        if early_stop_counter >= fixed["early_stop_patience"]:
            print(f" [EARLY STOP] No improvement for {fixed['early_stop_patience']} epochs.")
            break
    
    # Reload best checkpoint, and collect logits for held-out val set
    print(f"\nLoading best ckpt for fold {fold_idx+1}...")
    state_dict = torch.load(fold_ckpt_path, map_location="cpu")
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith("loss")}
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    
    fold_logits, fold_labels = [], []
    with torch.no_grad():
        for batch in model._validation_dl:
            batch = batch_to_device(batch, device)
            audio, audio_len, labels, labels_len = batch
            logits = model(input_signal=audio, input_signal_length=audio_len)
            T_logits = logits.shape[1]
            B = labels.shape[0]
            for i in range(B):
                valid_len = min(labels_len[i].item(), T_logits)
                fold_logits.append(logits[i, :valid_len, :].cpu().numpy())
                fold_labels.append(labels[i, :valid_len].cpu().numpy())
 
    pooled_logits = np.concatenate(fold_logits, axis=0)
    pooled_labels = np.concatenate(fold_labels, axis=0)
    print(f"Fold {fold_idx + 1}: {len(pooled_logits):,} val frames collected.")
    
    del model, optimizer
    torch.cuda.empty_cache()
    gc.collect()
 
    return pooled_logits, pooled_labels, best_val_ap

## Main Function
def parse_args():
    parser = argparse.ArgumentParser(description="Train MarbleNet speaker segmentation model.")
    parser.add_argument("--manifest_dir", required=True, help="Directory containing fold manifests.")
    parser.add_argument("--label_dir", required=True, help="Directory containing per-file .npy label files.")
    parser.add_argument("--checkpoint_dir", required=True, help="Directory to save fold checkpoints.")
    parser.add_argument("--logits_dir", required=True, help="Directory to save pooled val logits and labels.")
    parser.add_argument("--mlflow_db", required=True, help="MLFlow tracking URI (e.g. sqlite:///path/mlflow.db).")
    parser.add_argument("--run_name", default="sample_train_cicd", help="MLflow parent run name.")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_epochs", type=int, default=50)
    parser.add_argument("--freeze_epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--accumulation_steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()

def main():
    args = parse_args()
 
    manifest_dir = Path(args.manifest_dir)
    label_dir = Path(args.label_dir)
    checkpoint_dir = Path(args.checkpoint_dir)
    logits_dir = Path(args.logits_dir)
 
    for d in [checkpoint_dir, logits_dir]:
        d.mkdir(parents=True, exist_ok=True)
 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Device: {device} ({gpu_name})")
    
    # Bundle hparams and fixed params
    hparams = {
        "learning_rate": args.learning_rate,
        "weight_decay":  args.weight_decay,
        "batch_size":    args.batch_size,
    }
    
    fixed = {
        "num_epochs":         args.num_epochs,
        "freeze_epochs":      args.freeze_epochs,
        "early_stop_patience": args.patience,
        "accumulation_steps": args.accumulation_steps,
    }
 
    # Seeding, MLFlow and accumulators setup
    set_seed(args.seed)
    mlflow.set_tracking_uri(args.mlflow_db)
    mlflow.set_experiment("marblenet-retrain")
 
    all_val_logits = []
    all_val_labels = []
    fold_best_aps = []
    
    global_best_ap = -np.inf
    global_best_fold = -1
 
    with mlflow.start_run(run_name=args.run_name) as parent_run:
        mlflow.log_params({
            "model.architecture": "EncDecFrameClassificationModel",
            "model.pretrained_name": "vad_multilingual_frame_marblenet",
            "model.num_classes": NUM_CLASSES,
            "hardware.device": str(device),
            "hardware.gpu_name": gpu_name,
            **{f"hparam.{k}": v for k, v in hparams.items()},
            **{f"fixed.{k}": v for k, v in fixed.items()},
            "fixed.seed": args.seed,
            "fixed.n_folds": args.n_folds,
        })
 
        for fold_idx in range(args.n_folds):
            train_manifest = manifest_dir / f"fold{fold_idx + 1}_train.json"
            val_manifest = manifest_dir / f"fold{fold_idx + 1}_val.json"
 
            if not train_manifest.exists() or not val_manifest.exists():
                raise FileNotFoundError(
                    f"Manifests not found for fold {fold_idx + 1}. "
                    f"Run prepare_data.py first."
                )
 
            # Collect label paths from the training manifest
            label_paths_train = []
            with open(train_manifest) as f:
                for line in f:
                    entry = json.loads(line.strip())
                    audio_path = Path(entry["audio_filepath"])
                    label_path = label_dir / (audio_path.stem + ".npy")
                    if label_path.exists():
                        label_paths_train.append(str(label_path))
 
            print(f"\n{'='*60}")
            print(f"FOLD {fold_idx + 1} / {args.n_folds}  "
                  f"(train={len(label_paths_train)} files)")
            print(f"{'='*60}")
 
            with mlflow.start_run(run_name=f"{args.run_name}_fold{fold_idx + 1}", nested=True):
                mlflow.log_param("fold", fold_idx + 1)
                mlflow.log_params({f"hparam.{k}": v for k, v in hparams.items()})
 
                fold_logits, fold_labels, best_ap = train_one_fold(
                    fold_idx = fold_idx,
                    train_manifest = train_manifest,
                    val_manifest = val_manifest,
                    label_paths_train = label_paths_train,
                    checkpoint_dir = checkpoint_dir,
                    device = device,
                    hparams = hparams,
                    fixed = fixed,
                    seed = args.seed,
                )
 
                mlflow.log_metric("best_val_AP_student", best_ap)
 
            all_val_logits.append(fold_logits)
            all_val_labels.append(fold_labels)
            fold_best_aps.append(best_ap)
            print(f"Fold {fold_idx + 1} best val_AP_student: {best_ap:.4f}")
            
            if best_ap > global_best_ap:
                global_best_ap = best_ap
                global_best_fold = fold_idx + 1
 
        # CV Summary
        cv_mean = float(np.mean(fold_best_aps))
        cv_std = float(np.std(fold_best_aps))
        mlflow.log_metric("cv_student_AP_mean", cv_mean)
        mlflow.log_metric("cv_student_AP_std",  cv_std)
        
        global_best_path = checkpoint_dir / "global_best.pt"
        best_fold_ckpt = checkpoint_dir / f"fold{global_best_fold}_best.pt"
        shutil.copy(best_fold_ckpt, global_best_path)
        mlflow.log_param("global_best.fold", global_best_fold)
        mlflow.log_metric("global_best.val_AP_student", global_best_ap)
 
        print(f"\n{'='*60}")
        print(f"CV complete — Student AP: {cv_mean:.4f} ± {cv_std:.4f}")
        print(f"Global best: fold {global_best_fold} (val_AP_student={global_best_ap:.4f})")
        print(f"Saved to: {global_best_path}")
        print(f"{'='*60}")
 
    # Save pooled logits and labels
    pooled_logits = np.concatenate(all_val_logits, axis=0)
    pooled_labels = np.concatenate(all_val_labels, axis=0)
 
    logits_path = logits_dir / "cv_val_logits.npy"
    labels_path = logits_dir / "cv_val_labels.npy"
    np.save(logits_path, pooled_logits)
    np.save(labels_path, pooled_labels)
 
    print(f"\nPooled val logits saved to: {logits_path}")
    print(f"Pooled val labels saved to: {labels_path}")
    print(f"Total frames: {len(pooled_labels):,}")
    print("\nDone. Run evaluate.py next to derive the best threshold.")

if __name__ == "__main__":
    main()