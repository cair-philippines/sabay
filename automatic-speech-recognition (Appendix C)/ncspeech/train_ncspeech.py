"""
Part 2: Training.
 
Sweeps FASTCONFORMER_LR_CONFIGS across all folds, reading manifests that prepare_data_ncspeech.py already cached to disk.
Key note -- Checkpoint retention: unlike other training scripts, this script does NOT delete each fold's checkpoint after logging metrics.
Every fold's best checkpoint (weights-only, via ModelCheckpoint(save_weights_only=True)) is kept on disk under models/fastconformer-sweep/{lr_key}/fold{idx}/best.ckpt.
 
Usage:
    nohup python train_ncspeech.py > train_ncspeech.log 2>&1 &
    tail -f train_ncspeech.log
"""
import os
import gc
import time
import copy
 
import numpy as np
import pandas as pd
import torch
import mlflow
from mlflow.tracking import MlflowClient
 
from omegaconf import open_dict
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
 
from config_ncspeech import (
    ROOT,
    seed,
    set_seed,
    seed_lightning,
    N_FOLDS,
    SEARCH_EPOCHS,
    EARLY_STOP_PATIENCE,
    WEIGHT_DECAY,
    WARMUP_STEPS,
    BATCH_SIZE,
    NUM_WORKERS,
    FASTCONFORMER_LR_CONFIGS,
    load_fastconformer_fold_manifests,
    build_fastconformer_model,
    load_best_checkpoint_model,
    compute_cer_and_wer,
)

HF_TOKEN_PATH = None # Replace
 
with open(HF_TOKEN_PATH, "r") as f:
    hf_token = f.read().strip()
os.environ["HF_TOKEN"] = hf_token
 
SWEEP_ROOT = ROOT / "models" / "fastconformer-sweep"
 
 
# ---------------------------------------------------------------------------
# Per-epoch progress printout.
# NeMo would display "val_wer" but it is actually stored as CER in our MLFlow.
# This is because we can only toggle between WER and CER for NeMo models.
# ---------------------------------------------------------------------------
class EpochTimerCallback(Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        self._epoch_start = time.time()
 
    def on_train_epoch_end(self, trainer, pl_module):
        elapsed = time.time() - self._epoch_start
        epoch_num = trainer.current_epoch + 1
        total_epochs = trainer.max_epochs
        remaining = elapsed * (total_epochs - epoch_num)
 
        def _get(key):
            v = trainer.callback_metrics.get(key)
            return v.item() if hasattr(v, "item") else v
 
        val_cer = _get("val_wer")           # NeMo's key name; CER-valued
        val_cer_ctc = _get("val_wer_ctc")
        train_loss = _get("train_loss")
 
        if val_cer is not None:
            mlflow.log_metric("val_cer", val_cer, step=epoch_num)
        if val_cer_ctc is not None:
            mlflow.log_metric("val_cer_ctc", val_cer_ctc, step=epoch_num)
        if train_loss is not None:
            mlflow.log_metric("train_loss", train_loss, step=epoch_num)
 
        print(
            f"[epoch {epoch_num}/{total_epochs}] took {elapsed/60:.1f} min | "
            f"est. remaining this fold: {remaining/60:.1f} min | "
            f"val_cer: {val_cer}",
            flush=True,
        )
 
 
# ---------------------------------------------------------------------------
# Training for a single (lr_key, fold) pair
# ---------------------------------------------------------------------------
def train_fold_fastconformer(lr_key, lr_cfg, fold_idx):
    set_seed(seed)
    seed_lightning(seed)
 
    gc.collect()
    torch.cuda.empty_cache()
 
    train_manifest, val_manifest = load_fastconformer_fold_manifests(fold_idx)
 
    # Fresh restore per fold -- NeMo models must not be reused/mutated across.
    asr_model = build_fastconformer_model()
 
    ckpt_dir = SWEEP_ROOT / lr_key / f"fold{fold_idx}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
 
    checkpoint_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename="best",
        monitor="val_wer",  # CER-valued, see module docstring
        mode="min",
        save_top_k=1,
        save_last=False,
        save_weights_only=True,  # smaller file -- we only ever reload weights
    )
    early_stop = EarlyStopping(monitor="val_wer", patience=EARLY_STOP_PATIENCE, mode="min")
 
    trainer = Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        max_epochs=SEARCH_EPOCHS,
        check_val_every_n_epoch=1,
        logger=False,
        enable_checkpointing=True,
        deterministic="warn",
        callbacks=[EpochTimerCallback(), early_stop, checkpoint_cb],
    )
 
    # MUST precede setup_training_data/setup_optimization.
    # NeMo needs the trainer attached to compute max_steps for the scheduler.
    asr_model.set_trainer(trainer)
 
    cfg = copy.deepcopy(asr_model.cfg)
    with open_dict(cfg):
        cfg.train_ds.manifest_filepath = [train_manifest]
        cfg.train_ds.batch_size = BATCH_SIZE
        cfg.train_ds.num_workers = NUM_WORKERS
        cfg.train_ds.shuffle = True
        cfg.train_ds.pop("augmentor", None)  # 'resample' perturbation not registered in this env
 
        cfg.validation_ds.manifest_filepath = [val_manifest]
        cfg.validation_ds.batch_size = BATCH_SIZE
        cfg.validation_ds.num_workers = NUM_WORKERS
        cfg.validation_ds.shuffle = False
        cfg.validation_ds.pop("augmentor", None)
 
        cfg.optim.lr = lr_cfg["learning_rate"]
        cfg.optim.weight_decay = WEIGHT_DECAY
        if "sched" in cfg.optim:
            cfg.optim.sched.warmup_steps = WARMUP_STEPS
            if "min_lr" in cfg.optim.sched and cfg.optim.sched.min_lr is not None:
                cfg.optim.sched.min_lr = float(cfg.optim.sched.min_lr)
 
    asr_model.setup_training_data(cfg.train_ds)
    asr_model.setup_validation_data(cfg.validation_ds)
    asr_model.setup_optimization(cfg.optim)
 
    mlflow.log_param("lr_key", lr_key)
    mlflow.log_param("learning_rate", lr_cfg["learning_rate"])
    mlflow.log_param("weight_decay", WEIGHT_DECAY)
    mlflow.log_param("warmup_steps", WARMUP_STEPS)
    mlflow.log_param("batch_size", BATCH_SIZE)
    mlflow.log_param("search_epochs", SEARCH_EPOCHS)
    mlflow.log_param("early_stop_patience", EARLY_STOP_PATIENCE)
    if torch.cuda.is_available():
        mlflow.log_param("gpu", torch.cuda.get_device_name(0))
 
    train_start = time.time()
    trainer.fit(asr_model)
    training_min = (time.time() - train_start) / 60
    mlflow.log_metric("training_time_min", training_min)
 
    epochs_completed = trainer.current_epoch + 1
    stopped_early = epochs_completed < SEARCH_EPOCHS
 
    best_cer_raw = checkpoint_cb.best_model_score
    best_cer = float(best_cer_raw) if best_cer_raw is not None else None
    best_ckpt_path = checkpoint_cb.best_model_path or None
 
    mlflow.log_metric("epochs_completed", epochs_completed)
    mlflow.log_param("stopped_early", stopped_early)
    if best_cer is not None:
        mlflow.log_metric("best_cer", best_cer)
 
    status = "EARLY STOPPING" if stopped_early else "TRAINING COMPLETE"
    print(
        f"\n[{status}] Fold {fold_idx + 1}/{N_FOLDS} | {lr_key}\n"
        f"Epochs completed: {epochs_completed}\n"
        f"Best CER: {best_cer if best_cer is not None else 'n/a'}\n",
        flush=True,
    )
 
    print(f"best_ckpt_path resolved to: {best_ckpt_path!r}", flush=True)
    print(f"file exists on disk: {os.path.exists(best_ckpt_path) if best_ckpt_path else 'N/A'}", flush=True)
 
    independent_cer, independent_wer = None, None
 
    # Reload the best checkpoint for a predictions safety check.
    # Uses load_best_checkpoint_model()
    if best_ckpt_path is not None and os.path.exists(best_ckpt_path):
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            best_model = load_best_checkpoint_model(best_ckpt_path, device=device)
 
            val_df = pd.read_json(val_manifest, lines=True)
            audio_paths = val_df["audio_filepath"].tolist()
            references = val_df["text"].tolist()

            hyps = best_model.transcribe(audio_paths, batch_size=BATCH_SIZE, use_lhotse=False)
            hyp_texts = [h.text if hasattr(h, "text") else h for h in hyps]
 
            independent_cer, independent_wer = compute_cer_and_wer(
                predictions=hyp_texts, references=references
            )
            mlflow.log_metric("independent_cer_check", independent_cer)
            mlflow.log_metric("independent_wer_check", independent_wer)
 
            preds_dir = SWEEP_ROOT / lr_key
            preds_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"pred": hyp_texts, "label": references}).to_csv(
                preds_dir / f"fold{fold_idx}_val_preds.csv", index=False
            )
 
            n_empty = sum(1 for p in hyp_texts if p.strip() == "")
            if n_empty > 0.5 * len(hyp_texts):
                print(
                    f"[WARNING] {lr_key} fold {fold_idx}: {n_empty}/{len(hyp_texts)} "
                    f"predictions are empty -- possible decoder collapse, inspect "
                    f"{preds_dir / f'fold{fold_idx}_val_preds.csv'}.",
                    flush=True,
                )
 
            del best_model
        except Exception as e:
            print(f"[PREDICTIONS CHECK FAILED] {lr_key} fold {fold_idx}: {e}", flush=True)
    else:
        print(f"[WARNING] {lr_key} fold {fold_idx}: no checkpoint file found, skipping predictions check...", flush=True)
 
    # Checkpoint is deliberately KEPT (not deleted) -- unlike the MMS
    # sweep's cleanup step, since (a) you explicitly want the best
    # checkpoint retained this run, and (b) this checkpoint is far smaller
    # (~115M params, weights-only) than MMS's ~1B-param checkpoints, so
    # keeping every fold's best checkpoint isn't the disk-pressure concern
    # it would have been there.
    if best_ckpt_path is not None and os.path.exists(best_ckpt_path):
        mlflow.log_param("best_ckpt_path", best_ckpt_path)
        print(f"[KEPT] Best checkpoint for {lr_key}, fold {fold_idx} retained at {best_ckpt_path}", flush=True)
 
    del asr_model, trainer
    gc.collect()
    torch.cuda.empty_cache()
 
    return best_cer, independent_wer
 
 
# ---------------------------------------------------------------------------
# MLflow setup + resume helpers
# ---------------------------------------------------------------------------
os.environ["MLFLOW_EXPERIMENT_NAME"] = "sabay-ncspeech-lr-sweep-exp-2"
MLFLOW_DB = f"sqlite:///{ROOT / 'models' / 'whisper-small' / 'mlflow.db'}"
SWEEP_ROOT.mkdir(parents=True, exist_ok=True)
mlflow.set_tracking_uri(MLFLOW_DB)
mlflow.set_experiment("sabay-ncspeech-lr-sweep-exp-2")
 
client = MlflowClient()
_experiment = mlflow.get_experiment_by_name(os.environ["MLFLOW_EXPERIMENT_NAME"])
 
 
def finished_folds_ncspeech(lr_key, fold_idx):
    query = (
        f"params.lr_key = '{lr_key}' and "
        f"params.fold_idx = '{fold_idx}' and "
        f"status = 'FINISHED'"
    )
    runs = client.search_runs(experiment_ids=[_experiment.experiment_id], filter_string=query, max_results=1)
    return runs[0] if runs else None
 
 
def finished_lr_key(lr_key):
    query = f"tags.lr_key = '{lr_key}' and status = 'FINISHED'"
    runs = client.search_runs(
        experiment_ids=[_experiment.experiment_id],
        filter_string=query,
        order_by=["start_time DESC"],
    )
    for r in runs:
        if "mean_cer" in r.data.metrics:
            metrics = r.data.metrics
            fold_cers = [metrics[k] for k in sorted(metrics)
                         if k.startswith("fold") and k.endswith("_cer") and k not in ("mean_cer", "std_cer")]
            fold_wers = [metrics[k] for k in sorted(metrics)
                         if k.startswith("fold") and k.endswith("_wer") and k not in ("mean_wer", "std_wer")]
            r.fold_cers = fold_cers
            r.fold_wers = fold_wers
            return r
    return None
 
 
def terminate_stuck_runs():
    stuck = client.search_runs(experiment_ids=[_experiment.experiment_id], filter_string="status = 'RUNNING'")
    for run in stuck:
        print(run.data.tags.get("mlflow.runName"), run.info.run_id)
        client.set_terminated(run.info.run_id, status="FAILED")
 
 
# ---------------------------------------------------------------------------
# Full sweep
# ---------------------------------------------------------------------------
def run_ncspeech_sweep():
    results = []
 
    print("=" * 80)
    print("NCSPEECH / FASTCONFORMER LEARNING-RATE SWEEP")
    print("(manifests already cached by prepare_data_ncspeech.py)")
    print("=" * 80)
 
    for lr_key, lr_cfg in FASTCONFORMER_LR_CONFIGS.items():
        existing = finished_lr_key(lr_key)
        if existing is not None:
            print(f"[SKIP] {lr_key} already fully completed — mean_cer={existing.data.metrics['mean_cer']:.4f}", flush=True)
            results.append({
                "lr_key": lr_key,
                "learning_rate": lr_cfg["learning_rate"],
                "fold_cers": existing.fold_cers,
                "fold_wers": existing.fold_wers,
                "mean_cer": existing.data.metrics["mean_cer"],
                "std_cer": existing.data.metrics.get("std_cer"),
                "mean_wer": existing.data.metrics.get("mean_wer"),
                "std_wer": existing.data.metrics.get("std_wer"),
            })
            continue
 
        print("=" * 80)
        print(f"[NOW TRAINING] {lr_key} (learning_rate={lr_cfg['learning_rate']})")
        print("=" * 80, flush=True)
 
        try:
            with mlflow.start_run(run_name=lr_key) as parent_run:
                mlflow.log_param("lr_key", lr_key)
                mlflow.log_param("learning_rate", lr_cfg["learning_rate"])
                mlflow.set_tag("lr_key", lr_key)
                mlflow.log_param("search_epochs", SEARCH_EPOCHS)
                mlflow.log_param("early_stop_patience", EARLY_STOP_PATIENCE)
 
                fold_cers, fold_wers = [], []
 
                for fold_idx in range(N_FOLDS):
                    existing_fold = finished_folds_ncspeech(lr_key, fold_idx)
                    if existing_fold is not None:
                        print(f"[SKIP] {lr_key} fold{fold_idx} already finished — reusing logged metric", flush=True)
                        fold_cers.append(existing_fold.data.metrics["cer"])
                        if "wer" in existing_fold.data.metrics:
                            fold_wers.append(existing_fold.data.metrics["wer"])
                        continue
 
                    print(f"\n[FOLD {fold_idx + 1}/{N_FOLDS}]", flush=True)
                    try:
                        with mlflow.start_run(run_name=f"fold{fold_idx}", nested=True):
                            mlflow.log_param("lr_key", lr_key)
                            mlflow.log_param("fold_idx", fold_idx)
                            mlflow.set_tag("lr_key", lr_key)
 
                            best_cer, best_wer = train_fold_fastconformer(lr_key, lr_cfg, fold_idx)
                            if best_cer is None:
                                raise RuntimeError("no best_cer recorded (checkpoint never saved)")
 
                            mlflow.log_metric("cer", best_cer)
                            fold_cers.append(best_cer)
 
                            # best_wer comes from the independent predictions-check computation (compute_cer_and_wer), not from NeMo's own metric objects (which are CER-only after rebind_cer_metrics)
                            if best_wer is not None:
                                mlflow.log_metric("wer", best_wer)
                                fold_wers.append(best_wer)
                            else:
                                print(f"[WARNING] {lr_key} fold {fold_idx}: no WER recorded (predictions check failed)", flush=True)
 
                            time.sleep(15)
 
                    except Exception as e:
                        print(f"[FOLD FAILED] {lr_key} fold{fold_idx}: {e}", flush=True)
                        torch.cuda.empty_cache()
                        continue
 
                if not fold_cers:
                    print(f"[MODEL FAILED] {lr_key}: no folds succeeded", flush=True)
                    continue
 
                for i, cer in enumerate(fold_cers):
                    mlflow.log_metric(f"fold{i}_cer", cer)
                for i, wer in enumerate(fold_wers):
                    mlflow.log_metric(f"fold{i}_wer", wer)
 
                mean_cer = float(np.mean(fold_cers))
                std_cer = float(np.std(fold_cers))
                mlflow.log_metric("mean_cer", mean_cer)
                mlflow.log_metric("std_cer", std_cer)
 
                mean_wer, std_wer = None, None
                if fold_wers:
                    mean_wer = float(np.mean(fold_wers))
                    std_wer = float(np.std(fold_wers))
                    mlflow.log_metric("mean_wer", mean_wer)
                    mlflow.log_metric("std_wer", std_wer)
                else:
                    print(f"[WARNING] {lr_key}: no fold produced a WER value -- mean_wer/std_wer not logged", flush=True)
 
                results.append({
                    "lr_key": lr_key,
                    "learning_rate": lr_cfg["learning_rate"],
                    "fold_cers": fold_cers,
                    "fold_wers": fold_wers,
                    "mean_cer": mean_cer,
                    "std_cer": std_cer,
                    "mean_wer": mean_wer,
                    "std_wer": std_wer,
                })
 
        except Exception as e:
            print(f"[MODEL FAILURE] {lr_key}: {e}", flush=True)
            continue
 
    return results
 
 
def main():
    terminate_stuck_runs()
    ncspeech_results = run_ncspeech_sweep()
    if ncspeech_results:
        best = min(ncspeech_results, key=lambda r: r["mean_cer"])
        print(
            "Best learning_rate:", best["lr_key"],
            f"(lr={best['learning_rate']})",
            "mean CER:", best["mean_cer"],
            flush=True,
        )
    else:
        print("No learning_rate variants completed successfully.", flush=True)
 
 
if __name__ == "__main__":
    main()