"""
Part 2 (Wav2vec2-XLSR): Training.
Structurally mirrors previous training regimen.
 
Tracks to the SAME mlflow.db as the other models (models/whisper-small/mlflow.db), under its own experiment name, so all four sweeps are queryable from one file.
 
Usage:
    nohup python train_wav2vec2.py > train_sweep_wav2vec2.log 2>&1 &
    tail -f train_sweep_wav2vec2.log
"""

import os
 
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import gc
import time
import shutil
import numpy as np
import torch
import mlflow
from mlflow.tracking import MlflowClient
 
import evaluate
from transformers import (
    AutoModelForCTC,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    TrainerCallback,
)
 
from config_wav2vec2 import (
    ROOT,
    seed,
    set_seed,
    WAV2VEC2_LR_SWEEP,
    SEARCH_EPOCHS,
    EARLY_STOP_PATIENCE,
    N_FOLDS,
    WEIGHT_DECAY,
    LR_SCHEDULER_TYPE,
    WARMUP_STEPS,
    make_processor_wav2vec2,
    make_data_collator_wav2vec2,
    load_wav2vec2_fold_datasets,
)

HF_TOKEN_PATH = None # Replace
 
with open(HF_TOKEN_PATH, "r") as f:
    hf_token = f.read().strip()
os.environ["HF_TOKEN"] = hf_token
os.environ["HF_HUB_OFFLINE"] = "1"

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
cer_metric = evaluate.load("cer")
wer_metric = evaluate.load("wer")
 
 
def make_compute_metrics_wav2vec2(processor):
    def compute_metrics(pred):
        pred_logits = pred.predictions
        pred_ids = np.argmax(pred_logits, axis=-1)
 
        label_ids = pred.label_ids.copy()
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
 
        pred_str = processor.tokenizer.batch_decode(pred_ids)
        label_str = processor.tokenizer.batch_decode(label_ids, group_tokens=False)
 
        cer = cer_metric.compute(predictions=pred_str, references=label_str)
        wer = wer_metric.compute(predictions=pred_str, references=label_str)
        return {"cer": cer, "wer": wer}
    return compute_metrics


# ---------------------------------------------------------------------------
# Per-epoch progress printout
# ---------------------------------------------------------------------------
class EpochTimerCallback(TrainerCallback):
    def on_epoch_begin(self, args, state, control, **kwargs):
        self._epoch_start = time.time()
 
    def on_epoch_end(self, args, state, control, **kwargs):
        elapsed = time.time() - self._epoch_start
        epoch_num = int(round(state.epoch))
        total_epochs = int(args.num_train_epochs)
        remaining = elapsed * (total_epochs - epoch_num)
        print(
            f"[epoch {epoch_num}/{total_epochs}] "
            f"took {elapsed/60:.1f} min | "
            f"est. remaining this fold: {remaining/60:.1f} min",
            flush=True,
        )
 
 
# ---------------------------------------------------------------------------
# Training for a single (lr_key, fold) pair
# ---------------------------------------------------------------------------
def train_fold_wav2vec2(lr_key, lr_cfg, fold_idx, ds, processor, data_collator, compute_metrics):
    set_seed(seed)
 
    checkpoint = lr_cfg["checkpoint"]
 
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    torch.cuda.synchronize()
 
    model = AutoModelForCTC.from_pretrained(checkpoint)
    if lr_cfg.get("freeze_feature_encoder"):
        model.freeze_feature_encoder()
 
    use_bf16 = lr_cfg.get("precision") == "bf16" and torch.cuda.is_available()
 
    training_args = TrainingArguments(
        output_dir=f"{ROOT}/models/wav2vec2-xlsr-sweep/{lr_key}/fold{fold_idx}",
        per_device_train_batch_size=lr_cfg["batch_size"],
        per_device_eval_batch_size=lr_cfg["batch_size"],
        dataloader_num_workers=lr_cfg.get("num_workers", 2),
        dataloader_pin_memory=True,
        eval_accumulation_steps=4,
        gradient_accumulation_steps=lr_cfg["grad_accum"],
        learning_rate=lr_cfg["learning_rate"],
        weight_decay=WEIGHT_DECAY,
        lr_scheduler_type=LR_SCHEDULER_TYPE,
        warmup_steps=WARMUP_STEPS,
        optim=lr_cfg["optim"],
        num_train_epochs=SEARCH_EPOCHS,
        gradient_checkpointing=lr_cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=use_bf16,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        save_total_limit=2,
        save_only_model=True,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        report_to=["none"],
        disable_tqdm=True,
    )
 
    mlflow.log_param("model_checkpoint", checkpoint)
    mlflow.log_param("lr_key", lr_key)
    mlflow.log_param("learning_rate", lr_cfg["learning_rate"])
    mlflow.log_param("batch_size", lr_cfg["batch_size"])
    mlflow.log_param("grad_accum", lr_cfg["grad_accum"])
    mlflow.log_param("gradient_checkpointing", lr_cfg["gradient_checkpointing"])
    mlflow.log_param("freeze_feature_encoder", lr_cfg.get("freeze_feature_encoder", False))
    mlflow.log_param("weight_decay", WEIGHT_DECAY)
    mlflow.log_param("lr_scheduler_type", LR_SCHEDULER_TYPE)
    mlflow.log_param("warmup_steps", WARMUP_STEPS)
    mlflow.log_param("search_epochs", SEARCH_EPOCHS)
    mlflow.log_param("early_stop_patience", EARLY_STOP_PATIENCE)
    if torch.cuda.is_available():
        mlflow.log_param("gpu", torch.cuda.get_device_name(0))
 
    trainer = Trainer(
        args=training_args,
        model=model,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=EARLY_STOP_PATIENCE),
            EpochTimerCallback(),
        ],
    )
 
    train_start = time.time()
    trainer.train()
    train_elapsed = time.time() - train_start
    print(f"[TRAIN DONE] {lr_key} fold{fold_idx} took {train_elapsed/60:.1f} min", flush=True)
 
    eval_start = time.time()
    eval_metrics = trainer.evaluate()
    print(
        f"[EVAL DONE] {lr_key} fold{fold_idx} took {(time.time()-eval_start)/60:.1f} min | "
        f"cer={eval_metrics['eval_cer']:.4f} wer={eval_metrics['eval_wer']:.4f}",
        flush=True,
    )
 
    print(f"[CLEANUP] removing checkpoint dir for {lr_key} fold{fold_idx}...", flush=True)
    cleanup_start = time.time()
    shutil.rmtree(training_args.output_dir, ignore_errors=True)
    print(f"[CLEANUP] done in {time.time() - cleanup_start:.1f}s", flush=True)
    return trainer, eval_metrics, ds["validation"]
 
 
# ---------------------------------------------------------------------------
# MLflow setup + resume helpers
# ---------------------------------------------------------------------------
os.environ["MLFLOW_EXPERIMENT_NAME"] = "sabay-wav2vec2-xlsr-sweep-exp-1"
MLFLOW_DB = f"sqlite:///{ROOT / 'models' / 'whisper-small' / 'mlflow.db'}"
mlflow.set_tracking_uri(MLFLOW_DB)
mlflow.set_experiment("sabay-wav2vec2-xlsr-sweep-exp-1")
 
client = MlflowClient()
_experiment = mlflow.get_experiment_by_name(os.environ["MLFLOW_EXPERIMENT_NAME"])
 
 
def finished_folds_wav2vec2(lr_key, fold_idx):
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
            fold_cers = [metrics[k] for k in sorted(metrics) if k.startswith("fold") and k.endswith("_cer") and k not in ("mean_cer", "std_cer")]
            fold_wers = [metrics[k] for k in sorted(metrics) if k.startswith("fold") and k.endswith("_wer") and k not in ("mean_wer", "std_wer")]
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
# Full training
# ---------------------------------------------------------------------------
def run_wav2vec2_sweep():
    results = []
 
    print("=" * 80)
    print("wav2vec2-XLSR LEARNING-RATE SWEEP (datasets already cached by prepare_data_wav2vec2.py)")
    print("=" * 80)
 
    for lr_key, lr_cfg in WAV2VEC2_LR_SWEEP.items():
        existing = finished_lr_key(lr_key)
        if existing is not None:
            print(f"[SKIP] {lr_key} already fully completed — mean_cer={existing.data.metrics['mean_cer']:.4f}", flush=True)
            results.append({
                "lr_key": lr_key,
                "learning_rate": existing.data.params.get("learning_rate"),
                "checkpoint": existing.data.params.get("model_checkpoint"),
                "fold_cers": existing.fold_cers,
                "fold_wers": existing.fold_wers,
                "mean_cer": existing.data.metrics["mean_cer"],
                "std_cer": existing.data.metrics.get("std_cer"),
                "mean_wer": existing.data.metrics.get("mean_wer"),
                "std_wer": existing.data.metrics.get("std_wer"),
            })
            continue
 
        print("=" * 80)
        print(f"[NOW TRAINING] {lr_key} ({lr_cfg['checkpoint']}, lr={lr_cfg['learning_rate']})")
        print("=" * 80, flush=True)
 
        processor = make_processor_wav2vec2(lr_cfg["checkpoint"])
        data_collator = make_data_collator_wav2vec2(processor)
        compute_metrics = make_compute_metrics_wav2vec2(processor)
 
        try:
            with mlflow.start_run(run_name=lr_key) as parent_run:
                mlflow.log_param("lr_key", lr_key)
                mlflow.log_param("model_checkpoint", lr_cfg["checkpoint"])
                mlflow.log_param("learning_rate", lr_cfg["learning_rate"])
                mlflow.set_tag("lr_key", lr_key)
                mlflow.set_tag("model_checkpoint", lr_cfg["checkpoint"])
                mlflow.log_param("search_epochs", SEARCH_EPOCHS)
                mlflow.log_param("early_stop_patience", EARLY_STOP_PATIENCE)
 
                fold_cers, fold_wers = [], []
 
                for fold_idx in range(N_FOLDS):
                    existing_fold = finished_folds_wav2vec2(lr_key, fold_idx)
                    if existing_fold is not None:
                        print(f"[SKIP] {lr_key} fold{fold_idx} already finished — reusing logged metrics", flush=True)
                        fold_cers.append(existing_fold.data.metrics["cer"])
                        fold_wers.append(existing_fold.data.metrics["wer"])
                        continue
 
                    print(f"\n[FOLD {fold_idx + 1}/{N_FOLDS}]", flush=True)
                    try:
                        ds = load_wav2vec2_fold_datasets(fold_idx)
 
                        with mlflow.start_run(run_name=f"fold{fold_idx}", nested=True):
                            mlflow.log_param("lr_key", lr_key)
                            mlflow.log_param("fold_idx", fold_idx)
                            mlflow.set_tag("lr_key", lr_key)
 
                            trainer, eval_metrics, val_ds = train_fold_wav2vec2(
                                lr_key, lr_cfg, fold_idx,
                                ds=ds,
                                processor=processor,
                                data_collator=data_collator,
                                compute_metrics=compute_metrics,
                            )
                            best_cer = eval_metrics["eval_cer"]
                            best_wer = eval_metrics["eval_wer"]
 
                            mlflow.log_metric("cer", best_cer)
                            mlflow.log_metric("wer", best_wer)
 
                            fold_cers.append(best_cer)
                            fold_wers.append(best_wer)
 
                            del trainer, val_ds
                            gc.collect()
                            torch.cuda.empty_cache()
                            time.sleep(15)
 
                        del ds
                        gc.collect()
 
                    except Exception as e:
                        print(f"[FOLD FAILED] {lr_key} fold{fold_idx}: {e}", flush=True)
                        torch.cuda.empty_cache()
                        continue
 
                if not fold_cers:
                    print(f"[LR RUN FAILED] {lr_key}: no folds succeeded", flush=True)
                    continue
 
                for i, (cer, wer) in enumerate(zip(fold_cers, fold_wers)):
                    mlflow.log_metric(f"fold{i}_cer", cer)
                    mlflow.log_metric(f"fold{i}_wer", wer)
 
                mean_cer = float(np.mean(fold_cers))
                std_cer = float(np.std(fold_cers))
                mean_wer = float(np.mean(fold_wers))
                std_wer = float(np.std(fold_wers))
 
                mlflow.log_metric("mean_cer", mean_cer)
                mlflow.log_metric("std_cer", std_cer)
                mlflow.log_metric("mean_wer", mean_wer)
                mlflow.log_metric("std_wer", std_wer)
 
                results.append({
                    "lr_key": lr_key,
                    "learning_rate": lr_cfg["learning_rate"],
                    "checkpoint": lr_cfg["checkpoint"],
                    "fold_cers": fold_cers,
                    "fold_wers": fold_wers,
                    "mean_cer": mean_cer,
                    "std_cer": std_cer,
                    "mean_wer": mean_wer,
                    "std_wer": std_wer,
                })
 
        except Exception as e:
            print(f"[LR-LEVEL FAILURE] {lr_key}: {e}", flush=True)
            continue
 
        del processor, data_collator, compute_metrics
        gc.collect()
        torch.cuda.empty_cache()
 
    return results
 
 
def main():
    terminate_stuck_runs()
    wav2vec2_results = run_wav2vec2_sweep()
    if wav2vec2_results:
        best = min(wav2vec2_results, key=lambda r: r["mean_cer"])
        print("Best wav2vec2-XLSR learning rate:", best["lr_key"], "mean CER:", best["mean_cer"], flush=True)
    else:
        print("No wav2vec2-XLSR runs completed successfully.", flush=True)
 
 
if __name__ == "__main__":
    main()