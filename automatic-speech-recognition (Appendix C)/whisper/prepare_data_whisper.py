"""
Part 1: Data preparation.

Builds recording_df_asr from the raw transcription JSONs, constructs the
5-fold train/val splits, and pre-builds + caches every (feature_group, fold)
dataset to disk under FOLD_CACHE_ROOT.

This is deliberately kept CPU-only and free of any CUDA/model context, since
it uses num_proc>1 multiprocessing for the .map() calls. Mixing with
an active CUDA context causes hangs.

Usage:
    python prepare_data.py
"""

from config_whisper import (
    ROOT,
    build_recording_df_asr_pipeline,
    build_fold_splits,
    FEATURE_GROUPS,
    prebuild_group_to_disk,
)


def main():
    print('-' * 80)
    print("STEP 1: Building recording_df_asr from raw transcription files...")
    print('-' * 80)
    recording_df_asr = build_recording_df_asr_pipeline()

    print("\n" + '-' * 80)
    print("STEP 2: Building fold splits...")
    print('-' * 80)
    fold_splits, df_test = build_fold_splits(recording_df_asr, root=ROOT)

    print("\n" + '-' * 80)
    print("STEP 3: Pre-building + caching fold datasets (by feature extractor)...")
    print('-' * 80)
    for group_name, group_cfg in FEATURE_GROUPS.items():
        prebuild_group_to_disk(group_name, group_cfg, fold_splits, drop_blank=True, num_proc=4)

    print("\nAll fold datasets cached. Run train_whisper.py now.")

if __name__ == "__main__":
    main()