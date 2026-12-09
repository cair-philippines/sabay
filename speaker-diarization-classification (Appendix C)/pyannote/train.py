"""
Train - PyAnnote Segmentation (fine-tuning)

Fine-tunes a pretrained pyannote segmentation model (default: the "powerset"
checkpoint) on the `SpeakerDiarization` task for each of the 5 folds
registered via `prepare_data.py`. Uses Adam (lr=1e-4), early stopping and
checkpointing on the task's validation monitor metric (as in the notebook's
"Speaker Diarization Fine-tuning" section).

Requires `prepare_data.py` to have been run first (produces the protocol YAML
consumed here via `pyannote.database.registry`).

Usage:
    python train.py --yaml-path ../../data/sensitive/protocol_database.yml \
                     --base-model ../../models/powerset/powerset_pretrained.ckpt \
                     --output-dir ../../models/pyannote-custom \
                     --fold 1
    # repeat/loop over --fold 1..5
"""
import argparse
import os
import sys
from types import MethodType

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import set_seed, SEED  # noqa: E402


def build_trainer(model, max_epochs: int, output_dir: str, fold: int):
    from lightning.pytorch import Trainer
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, RichProgressBar

    monitor, direction = model.task.val_monitor
    checkpoint = ModelCheckpoint(
        monitor=monitor,
        mode=direction,
        save_top_k=1,
        every_n_epochs=1,
        save_last=False,
        save_weights_only=False,
        dirpath=os.path.join(output_dir, f"fold_{fold}", "checkpoints"),
        filename="{epoch}",
        verbose=False,
    )
    early_stopping = EarlyStopping(
        monitor=monitor,
        mode=direction,
        min_delta=0.0,
        patience=10,
        strict=True,
        verbose=False,
    )
    trainer = Trainer(
        accelerator="cuda",
        deterministic=True,
        callbacks=[RichProgressBar(), checkpoint, early_stopping],
        max_epochs=max_epochs,
        gradient_clip_val=0.5,
    )
    return trainer, checkpoint


def train_fold(
    yaml_path: str,
    base_model_path: str,
    fold: int,
    output_dir: str,
    learning_rate: float = 1e-4,
    max_epochs: int = 50,
    max_speakers_per_chunk: int = 3,
    max_speakers_per_frame: int = 2,
):
    from pyannote.database import registry, FileFinder
    from pyannote.audio import Model
    from pyannote.audio.tasks import SpeakerDiarization
    from torch.optim import Adam

    registry.load_database(yaml_path)
    protocol = registry.get_protocol(
        f"MyDatabase.SpeakerDiarization.Fold_{fold}", preprocessors={"audio": FileFinder()}
    )

    model = Model.from_pretrained(base_model_path)
    duration = model.specifications.duration

    model.task = SpeakerDiarization(
        protocol,
        duration=duration,
        max_speakers_per_chunk=max_speakers_per_chunk,
        max_speakers_per_frame=max_speakers_per_frame,
        pin_memory=True,
        num_workers=0,
    )
    model.prepare_data()
    model.setup()

    def configure_optimizers(self):
        return Adam(self.parameters(), lr=learning_rate)

    model.configure_optimizers = MethodType(configure_optimizers, model)

    trainer, checkpoint = build_trainer(model, max_epochs, output_dir, fold)
    trainer.fit(model)

    print(f"[Fold {fold}] Best checkpoint: {checkpoint.best_model_path}")
    return checkpoint.best_model_path


def main(
    yaml_path: str,
    base_model: str,
    output_dir: str,
    fold: int,
    learning_rate: float,
    max_epochs: int,
    seed: int = SEED,
):
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)
    best_ckpt = train_fold(
        yaml_path=yaml_path,
        base_model_path=base_model,
        fold=fold,
        output_dir=output_dir,
        learning_rate=learning_rate,
        max_epochs=max_epochs,
    )

    with open(os.path.join(output_dir, f"fold_{fold}_best_checkpoint.txt"), "w") as f:
        f.write(best_ckpt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune a pyannote segmentation model for one fold.")
    parser.add_argument("--yaml-path", default="../../data/sensitive/protocol_database.yml")
    parser.add_argument(
        "--base-model",
        default="../../models/powerset/powerset_pretrained.ckpt",
        help="Path to the pretrained segmentation checkpoint to fine-tune",
    )
    parser.add_argument("--output-dir", default="../../models/pyannote-custom")
    parser.add_argument("--fold", type=int, required=True, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    main(
        args.yaml_path,
        args.base_model,
        args.output_dir,
        args.fold,
        args.learning_rate,
        args.max_epochs,
        args.seed,
    )
