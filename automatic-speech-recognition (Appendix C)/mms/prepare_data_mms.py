"""
Part 1: Data preparation.

Reuses the exact same recording_df_asr / fold splits as the Whisper training.

Usage:
    python prepare_data_mms.py
"""
from config_mms import (
    ROOT,
    MMS_MODEL_CONFIGS,
    build_recording_df_asr_pipeline,
    build_fold_splits,
    prebuild_mms_checkpoint_to_disk,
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
    print("STEP 3: Pre-building + caching fold datasets...")
    print('-' * 80)
    for model_key, model_cfg in MMS_MODEL_CONFIGS.items():
        prebuild_mms_checkpoint_to_disk(model_key, model_cfg, fold_splits, num_proc=1)

    print("\nAll MMS fold datasets cached. Run train_mms.py now.")

if __name__ == "__main__":
    main()