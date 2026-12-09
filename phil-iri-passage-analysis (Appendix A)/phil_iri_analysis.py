"""
PHIL-IRI Phoneme Analysis (Appendix A.4)

Analyzes the phonetic composition of Tagalog PHIL-IRI reading passages
(plain-text `.txt` files) using `epitran` IPA transliteration:

  - Unique phoneme coverage per passage, and which corpus-wide phonemes each
    passage is missing (`unique_phonemes_analysis`).
  - Contiguous vowel-cluster / consonant-cluster frequency per passage, e.g.
    diphthongs like "ai" or consonant clusters like "st"
    (`vowel_combination_analysis`).

Usage:
    python phil_iri_analysis.py --input-dir ./passages --output-dir ../reports/phil_iri
"""
import argparse
import glob
import json
import os
import re
from pathlib import Path

import epitran
import pandas as pd

TAGALOG_IPA = epitran.Epitran("tgl-Latn")
VOWELS = {"a", "e", "i", "o", "u"}


# ---------------------------------------------------------------------------
# Shared corpus loading / transliteration (used by both analyses below, so
# epitran is only ever invoked once per passage regardless of how many
# analyses are run)
# ---------------------------------------------------------------------------
def load_stories(input_dir: str) -> dict:
    """
    Reads every .txt file in `input_dir` into a list of lines.

    Args:
        input_dir: Directory containing PHIL-IRI passage .txt files.

    Returns:
        dict mapping file path -> list of lines (newline-stripped).
    """
    stories = {}
    for file_path in sorted(glob.glob(os.path.join(input_dir, "*.txt"))):
        with open(file_path, "r") as f:
            stories[file_path] = [line.rstrip("\n") for line in f.readlines()]
    return stories


def word_to_phonemes(word: str) -> list:
    """Strips non-alphabetic characters from a word and returns its IPA phoneme sequence."""
    cleaned = re.sub(r"[^A-Za-z]", "", word)
    if not cleaned:
        return []
    return TAGALOG_IPA.trans_list(cleaned)


def build_phoneme_corpus(input_dir: str) -> dict:
    """
    Transliterates every word in every passage to its IPA phoneme sequence,
    once, so `unique_phonemes_analysis` and `vowel_combination_analysis` don't
    each re-invoke epitran over the same text.

    Args:
        input_dir: Directory containing PHIL-IRI passage .txt files.

    Returns:
        dict mapping file path -> list of per-word phoneme sequences (in
        reading order; empty/non-alphabetic "words" are dropped).
    """
    corpus = {}
    for file_path, lines in load_stories(input_dir).items():
        words_phonemes = []
        for line in lines:
            for word in line.split(" "):
                phonemes = word_to_phonemes(word)
                if phonemes:
                    words_phonemes.append(phonemes)
        corpus[file_path] = words_phonemes
    return corpus


# ---------------------------------------------------------------------------
# Unique Phonemes Analysis
# ---------------------------------------------------------------------------
def unique_phonemes_analysis(corpus: dict):
    """
    Counts phoneme frequency per passage and each passage's phonemic-coverage
    gap relative to the full phoneme inventory observed across the corpus.

    Args:
        corpus: dict from `build_phoneme_corpus`.

    Returns:
        unique_phoneme_counts: file path -> number of distinct phonemes used.
        missing_phoneme_counts: file path -> number of corpus-wide phonemes
            NOT used in that passage.
        missing_phonemes: file path -> set of corpus-wide phonemes NOT used
            in that passage.
    """
    phoneme_counts = {}
    for file_path, words in corpus.items():
        counts = {}
        for phonemes in words:
            for phoneme in phonemes:
                counts[phoneme] = counts.get(phoneme, 0) + 1
        phoneme_counts[file_path] = counts

    unique_phoneme_counts = {file_path: len(counts) for file_path, counts in phoneme_counts.items()}

    corpus_phonemes = set()
    for counts in phoneme_counts.values():
        corpus_phonemes.update(counts.keys())

    missing_phoneme_counts = {}
    missing_phonemes = {}
    for file_path, counts in phoneme_counts.items():
        missing = corpus_phonemes - set(counts.keys())
        missing_phoneme_counts[file_path] = len(missing)
        missing_phonemes[file_path] = missing

    return unique_phoneme_counts, missing_phoneme_counts, missing_phonemes


# ---------------------------------------------------------------------------
# Vowel/Consonant Cluster Analysis
# ---------------------------------------------------------------------------
def extract_clusters(phonemes: list):
    """
    Splits one word's phoneme sequence into its contiguous vowel-cluster and
    consonant-cluster groups, e.g. ['t', 'a', 'i', 'n'] -> vowel cluster
    "ai", consonant clusters "t" and "n".

    Args:
        phonemes: IPA phoneme sequence for a single word.

    Returns:
        (vowel_clusters, consonant_clusters): lists of cluster strings, in
        left-to-right order.
    """
    vowel_clusters, consonant_clusters = [], []
    current_group = ""
    current_is_vowel = None

    for phoneme in phonemes:
        is_vowel = phoneme in VOWELS
        if current_is_vowel is None or is_vowel == current_is_vowel:
            current_group += phoneme
        else:
            (vowel_clusters if current_is_vowel else consonant_clusters).append(current_group)
            current_group = phoneme
        current_is_vowel = is_vowel

    if current_group:
        (vowel_clusters if current_is_vowel else consonant_clusters).append(current_group)

    return vowel_clusters, consonant_clusters


def vowel_combination_analysis(corpus: dict):
    """
    Counts contiguous vowel-cluster and consonant-cluster frequency per
    passage (clusters never span a word boundary).

    Args:
        corpus: dict from `build_phoneme_corpus`.

    Returns:
        (vowel_counts, consonant_counts): each a dict mapping
        file path -> {cluster: count}.
    """
    vowel_counts, consonant_counts = {}, {}

    for file_path, words in corpus.items():
        v_counts, c_counts = {}, {}
        for phonemes in words:
            vowel_clusters, consonant_clusters = extract_clusters(phonemes)
            for cluster in vowel_clusters:
                v_counts[cluster] = v_counts.get(cluster, 0) + 1
            for cluster in consonant_clusters:
                c_counts[cluster] = c_counts.get(cluster, 0) + 1
        vowel_counts[file_path] = v_counts
        consonant_counts[file_path] = c_counts

    return vowel_counts, consonant_counts


# ---------------------------------------------------------------------------
# Saving + CLI
# ---------------------------------------------------------------------------
def save_results(output_dir: str, unique_counts: dict, missing_counts: dict,
                  vowel_counts: dict, consonant_counts: dict) -> None:
    """Saves phoneme-coverage results as a CSV and cluster-frequency results as JSON."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    coverage_path = os.path.join(output_dir, "phoneme_coverage.csv")
    pd.DataFrame({"unique_phonemes": unique_counts, "missing_phonemes": missing_counts}).to_csv(coverage_path)

    with open(os.path.join(output_dir, "vowel_clusters.json"), "w") as f:
        json.dump(vowel_counts, f, indent=2)
    with open(os.path.join(output_dir, "consonant_clusters.json"), "w") as f:
        json.dump(consonant_counts, f, indent=2)

    print(f"Saved PHIL-IRI phoneme analysis to {output_dir}")


def main():
    """Runs the PHIL-IRI phoneme coverage and cluster-frequency analyses and reports/saves the results."""
    parser = argparse.ArgumentParser(
        description="Run PHIL-IRI phoneme coverage and cluster-frequency analysis on Tagalog passages.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python phil_iri_analysis.py --input-dir ./passages --output-dir ../reports/phil_iri
        """,
    )
    parser.add_argument("--input-dir", default=".", help="Directory containing PHIL-IRI passage .txt files (default: current directory)")
    parser.add_argument("--output-dir", default=None, help="Where to save results (CSV/JSON); if omitted, results are only printed")
    args = parser.parse_args()

    if not glob.glob(os.path.join(args.input_dir, "*.txt")):
        raise FileNotFoundError(f"No .txt passage files found in {args.input_dir!r}.")

    corpus = build_phoneme_corpus(args.input_dir)
    unique_counts, missing_counts, missing_sets = unique_phonemes_analysis(corpus)
    vowel_counts, consonant_counts = vowel_combination_analysis(corpus)

    print("=== Unique phoneme coverage ===")
    for file_path, count in unique_counts.items():
        print(f"  {file_path}: {count} unique phonemes ({missing_counts[file_path]} missing vs. corpus)")

    if args.output_dir:
        save_results(args.output_dir, unique_counts, missing_counts, vowel_counts, consonant_counts)


if __name__ == "__main__":
    main()
