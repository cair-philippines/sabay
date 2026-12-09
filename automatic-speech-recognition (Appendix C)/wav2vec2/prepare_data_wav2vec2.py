"""
Phase 1 (wav2vec2-XLSR): Data preparation.
Reuses the exact same recording_df_asr / fold splits as the Whisper, MMS, and NCSpeech training.
 
Usage:
    python prepare_data_wav2vec2.py
"""

from config_wav2vec2 import (
    ROOT,
    TEXT_COL,
    WAV2VEC2_CHECKPOINT,
    build_recording_df_asr_pipeline,
    build_fold_splits,
    make_processor_wav2vec2,
    check_vocab_coverage,
    check_tokenizer_roundtrip,
    prebuild_wav2vec2_to_disk,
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
    print(f"STEP 3: Loading processor for {WAV2VEC2_CHECKPOINT}")
    print('-' * 80)
    processor = make_processor_wav2vec2(WAV2VEC2_CHECKPOINT)
 
    print("\n--- Vocab coverage check ---")
    check_vocab_coverage(processor, fold_splits)
 
    print("\n--- Tokenizer check ---")
    sample_text = fold_splits[0][1].iloc[0][TEXT_COL]
    ok = check_tokenizer_roundtrip(processor, sample_text)
    print("Roundtrip OK" if ok else "Roundtrip MISMATCH -- see warning above")
 
    print("\n" + '-' * 80)
    print("STEP 4: Pre-building + caching fold datasets...")
    print('-' * 80)
    prebuild_wav2vec2_to_disk(fold_splits, processor, num_proc=1)
 
    print("\nAll wav2vec2-XLSR fold datasets cached. Run train_wav2vec2.py now.")
 
if __name__ == "__main__":
    main()
