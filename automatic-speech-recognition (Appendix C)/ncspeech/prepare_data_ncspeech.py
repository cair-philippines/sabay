"""
Part 1: Data preparation.

Reuses the exact same recording_df_asr / fold splits logic as the Whisper and MMS sweeps. 

Key differences: 
* This is a NeMo model, so it consumes a plain JSON-lines manifest ({"audio_filepath", "duration", "text"}) and does feature extraction + BPE tokenization on the fly at train time.
* Regardless of training one or multiple models, all of them would read from the created manifest files.

Usage:
    python prepare_data_ncspeech.py
"""
from config_ncspeech import (
    ROOT,
    build_recording_df_asr_pipeline,
    build_fold_splits,
    prebuild_fastconformer_manifests,
)


def main():
    print('-' * 80)
    print("STEP 1: Building recording_df_asr...")
    print('-' * 80)
    recording_df_asr = build_recording_df_asr_pipeline()

    print("\n" + '-' * 80)
    print("STEP 2: Building fold splits...")
    print('-' * 80)
    fold_splits, df_test = build_fold_splits(recording_df_asr, root=ROOT)

    print("\n" + '-' * 80)
    print("STEP 3: Building + caching per-fold NeMo manifests...")
    print('-' * 80)
    prebuild_fastconformer_manifests(fold_splits)

    print("\nAll FastConformer fold manifests cached. Run train_ncspeech.py now.")


if __name__ == "__main__":
    main()