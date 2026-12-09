"""
Part 2: Training sweep.

Runs mms-1b-fl102 / mms-1b-all / mms-1b-l1107 across all folds, reading datasets that prepare_data_mms.py already cached to disk.
Note that several Whisper-specific pieces don't apply to a CTC model and have been removed.
  * Seq2SeqTrainer / Seq2SeqTrainingArguments -> usual Trainer / TrainingArguments
  * compute_metrics decodes CTC logits (argmax over vocab dim) instead of reading already-generated token ids.
  * torch.use_deterministic_algorithms(..., warn_only=True)

Usage:
    nohup python train_mms.py > train_mms.log 2>&1 &
    tail -f train_mms.log
"""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True" # Reduces allocator fragmentation pressure

import gc
import time
import shutil
import numpy as np
import torch
import mlflow
from mlflow.tracking import MlflowClient
import evaluate
from transformers import (
    Wav2Vec2ForCTC,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    TrainerCallback,
)

from config_mms import (
    ROOT,
    seed,
    set_seed,
    MMS_MODEL_CONFIGS,
    SEARCH_EPOCHS,
    EARLY_STOP_PATIENCE,
    N_FOLDS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    LR_SCHEDULER_TYPE,
    WARMUP_STEPS,
    make_processor_mms,
    make_data_collator_mms,
    load_mms_fold_datasets,
)

HF_TOKEN_PATH = None # Replace

with open(HF_TOKEN_PATH, "r") as f:
    hf_token = f.read().strip()
os.environ["HF_TOKEN"] = hf_token
os.environ["HF_HUB_OFFLINE"] = "1"

# ---------------------------------------------------------------------------
# Metrics -- CTC decoding
# ---------------------------------------------------------------------------
cer_metric = evaluate.load("cer")
wer_metric = evaluate.load("wer")

def make_compute_metrics_mms(processor):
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
# Training for a single (model_key, fold) pair
# ---------------------------------------------------------------------------
def train_fold_mms(model_key, model_cfg, fold_idx, ds, processor, data_collator, compute_metrics):
    set_seed(seed)

    checkpoint = model_cfg["checkpoint"]

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    torch.cuda.synchronize()

    model = Wav2Vec2ForCTC.from_pretrained(
        checkpoint,
        target_lang=model_cfg["target_lang"],
        ignore_mismatched_sizes=True,
    )
    model.freeze_feature_encoder()

    use_bf16 = model_cfg.get("precision") == "bf16" and torch.cuda.is_available()

    training_args = TrainingArguments(
        output_dir=f"{ROOT}/models/mms-sweep/{model_key}/fold{fold_idx}",
        per_device_train_batch_size=model_cfg["batch_size"],
        per_device_eval_batch_size=model_cfg["batch_size"],
        dataloader_num_workers=model_cfg.get("num_workers", 2),
        dataloader_pin_memory=True,
        eval_accumulation_steps=4,
        gradient_accumulation_steps=model_cfg["grad_accum"],
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        lr_scheduler_type=LR_SCHEDULER_TYPE,
        warmup_steps=WARMUP_STEPS,
        num_train_epochs=SEARCH_EPOCHS,
        gradient_checkpointing=model_cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=model_cfg.get("optim", "adamw_bnb_8bit"),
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
    mlflow.log_param("model_key", model_key)
    mlflow.log_param("target_lang", model_cfg["target_lang"])
    mlflow.log_param("batch_size", model_cfg["batch_size"])
    mlflow.log_param("grad_accum", model_cfg["grad_accum"])
    mlflow.log_param("gradient_checkpointing", model_cfg["gradient_checkpointing"])
    mlflow.log_param("optimizer", model_cfg.get("optim", "adamw_bnb_8bit"))
    mlflow.log_param("learning_rate", LEARNING_RATE)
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
    training_min = (time.time() - train_start) / 60
    mlflow.log_metric("training_time_min", training_min)

    eval_metrics = trainer.evaluate()
    for log in trainer.state.log_history:
        if "epoch" not in log:
            continue
        step = int(round(log["epoch"]))
        if "loss" in log:
            mlflow.log_metric("train_loss", log["loss"], step=step)
        if "eval_loss" in log:
            mlflow.log_metric("eval_loss", log["eval_loss"], step=step)
        if "eval_cer" in log:
            mlflow.log_metric("eval_cer", log["eval_cer"], step=step)
        if "eval_wer" in log:
            mlflow.log_metric("eval_wer", log["eval_wer"], step=step)

    train_loss = None
    for log in reversed(trainer.state.log_history):
        if "loss" in log:
            train_loss = log["loss"]
            break

    best_cer = eval_metrics["eval_cer"]
    mlflow.log_metric("best_cer", best_cer)
    mlflow.log_metric("epochs_completed", trainer.state.epoch)
    mlflow.log_metric("steps_completed", trainer.state.global_step)

    stopped_early = trainer.state.global_step < trainer.state.max_steps
    mlflow.log_param("stopped_early", stopped_early)
    status = "EARLY STOPPING" if stopped_early else "TRAINING COMPLETE"
    print(
        f"\n[{status}] Fold {fold_idx + 1}/{N_FOLDS} | {model_key}\n"
        f"Epoch: {trainer.state.epoch:.2f}\n"
        f"Train Loss: {train_loss:.4f}\n"
        f"Validation Loss: {eval_metrics['eval_loss']:.4f}\n"
        f"Best CER: {trainer.state.best_metric:.4f}\n",
        flush=True,
    )

    preds = trainer.predict(ds["validation"])
    pred_ids = np.argmax(preds.predictions, axis=-1)
    pred_str = processor.tokenizer.batch_decode(pred_ids)
    label_ids = preds.label_ids.copy()
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
    label_str = processor.tokenizer.batch_decode(label_ids, group_tokens=False)

    import pandas as pd
    preds_dir = ROOT / "models" / "mms-sweep" / model_key
    preds_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"pred": pred_str, "label": label_str}).to_csv(
        preds_dir / f"fold{fold_idx}_val_preds.csv", index=False
    )
    n_empty = sum(1 for p in pred_str if p.strip() == "")
    if n_empty > 0.5 * len(pred_str):
        print(
            f"[WARNING] {model_key} fold {fold_idx}: {n_empty}/{len(pred_str)} "
            f"predictions are empty -- possible CTC collapse, inspect "
            f"{preds_dir / f'fold{fold_idx}_val_preds.csv'}.",
            flush=True,
        )

    print(f"[CLEANUP] Removing checkpoint for {model_key} fold {fold_idx}...", flush=True)
    cleanup_start = time.time()
    shutil.rmtree(training_args.output_dir, ignore_errors=True)
    print(f"[CLEANUP] Done in {time.time() - cleanup_start:.1f}s", flush=True)
    return trainer, eval_metrics, ds["validation"]


# ---------------------------------------------------------------------------
# MLflow setup + resume helpers
# ---------------------------------------------------------------------------
os.environ["MLFLOW_EXPERIMENT_NAME"] = "sabay-mms-sweep-exp-1"
MLFLOW_DB = f"sqlite:///{ROOT / 'models' / 'whisper-small' / 'mlflow.db'}"
mlflow.set_tracking_uri(MLFLOW_DB)
mlflow.set_experiment("sabay-mms-sweep-exp-1")

client = MlflowClient()
_experiment = mlflow.get_experiment_by_name(os.environ["MLFLOW_EXPERIMENT_NAME"])


def finished_folds_mms(model_key, fold_idx):
    query = (
        f"params.model_key = '{model_key}' and "
        f"params.fold_idx = '{fold_idx}' and "
        f"status = 'FINISHED'"
    )
    runs = client.search_runs(experiment_ids=[_experiment.experiment_id], filter_string=query, max_results=1)
    return runs[0] if runs else None


def finished_model_key(model_key):
    query = f"tags.model_key = '{model_key}' and status = 'FINISHED'"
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
# Full sweep
# ---------------------------------------------------------------------------
def run_mms_sweep():
    results = []

    print("=" * 80)
    print("MMS SWEEP (datasets already cached by prepare_data_mms.py)")
    print("=" * 80)

    for model_key, model_cfg in MMS_MODEL_CONFIGS.items():
        existing = finished_model_key(model_key)
        if existing is not None:
            print(f"[SKIP] {model_key} already completed | mean CER={existing.data.metrics['mean_cer']:.4f}", flush=True)
            results.append({
                "model_key": model_key,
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
        print(f"[NOW TRAINING] {model_key} ({model_cfg['checkpoint']}, target_lang={model_cfg['target_lang']})")
        print("=" * 80, flush=True)

        processor = make_processor_mms(model_cfg["checkpoint"], model_cfg["target_lang"])
        data_collator = make_data_collator_mms(processor)
        compute_metrics = make_compute_metrics_mms(processor)

        try:
            with mlflow.start_run(run_name=model_key) as parent_run:
                mlflow.log_param("model_key", model_key)
                mlflow.log_param("model_checkpoint", model_cfg["checkpoint"])
                mlflow.set_tag("model_key", model_key)
                mlflow.set_tag("model_checkpoint", model_cfg["checkpoint"])
                mlflow.log_param("search_epochs", SEARCH_EPOCHS)
                mlflow.log_param("early_stop_patience", EARLY_STOP_PATIENCE)

                fold_cers, fold_wers = [], []

                for fold_idx in range(N_FOLDS):
                    existing_fold = finished_folds_mms(model_key, fold_idx)
                    if existing_fold is not None:
                        print(f"[SKIP] {model_key} fold {fold_idx} already finished | Reusing logged metrics", flush=True)
                        fold_cers.append(existing_fold.data.metrics["cer"])
                        fold_wers.append(existing_fold.data.metrics["wer"])
                        continue

                    print(f"\n[FOLD {fold_idx + 1}/{N_FOLDS}]", flush=True)
                    try:
                        ds = load_mms_fold_datasets(model_key, fold_idx)

                        with mlflow.start_run(run_name=f"fold{fold_idx}", nested=True):
                            mlflow.log_param("model_key", model_key)
                            mlflow.log_param("fold_idx", fold_idx)
                            mlflow.set_tag("model_key", model_key)

                            trainer, eval_metrics, val_ds = train_fold_mms(
                                model_key, model_cfg, fold_idx,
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
                        print(f"[FOLD FAILED] {model_key} fold {fold_idx}: {e}", flush=True)
                        torch.cuda.empty_cache()
                        continue

                if not fold_cers:
                    print(f"[MODEL FAILED] {model_key}: no folds succeeded", flush=True)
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
                    "model_key": model_key,
                    "checkpoint": model_cfg["checkpoint"],
                    "fold_cers": fold_cers,
                    "fold_wers": fold_wers,
                    "mean_cer": mean_cer,
                    "std_cer": std_cer,
                    "mean_wer": mean_wer,
                    "std_wer": std_wer,
                })

        except Exception as e:
            print(f"[MODEL FAILURE] {model_key}: {e}", flush=True)
            continue

        del processor, data_collator, compute_metrics
        gc.collect()
        torch.cuda.empty_cache()

    return results


def main():
    terminate_stuck_runs()
    mms_results = run_mms_sweep()
    if mms_results:
        best = min(mms_results, key=lambda r: r["mean_cer"])
        print("Best MMS checkpoint:", best["model_key"], "mean CER:", best["mean_cer"], flush=True)
    else:
        print("No MMS checkpoints completed successfully.", flush=True)


if __name__ == "__main__":
    main()