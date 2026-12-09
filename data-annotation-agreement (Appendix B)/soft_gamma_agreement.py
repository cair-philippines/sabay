"""
Soft-Gamma Agreement for Reliability of Annotations

Computes soft-gamma inter-annotator agreement (via `pygamma_agreement`)
across every recording that was independently annotated by exactly two
annotators. Each double-annotated recording's segments are appended to one
shared `Continuum`, offset by a running duration so consecutive recordings
don't collide on the same agreement timeline.

Usage:
    python soft_gamma_agreement.py
    python soft_gamma_agreement.py --annotations-dir ../../data/bronze/annotations \
        --output-path ../../reports/gamma_agreement.json
"""
import argparse
import glob
import json
import os
import re
from pathlib import Path

import numpy as np

ANNOTATIONS_DIR = "../../data/bronze/annotations"
REQUIRED_ANNOTATOR_COUNT = 2
FLOAT_EPSILON = 1e-4  # keeps consecutive recordings' offset segments from touching on the shared timeline

# Maps a Label Studio account email to a short display alias; anything else
# falls back to DEFAULT_ANNOTATOR_ALIAS (matches the original two-annotator setup).
ANNOTATOR_ALIASES = {"annotator1@example.com": "Annotator1"}
DEFAULT_ANNOTATOR_ALIAS = "Annotator2"

# CombinedCategoricalDissimilarity weights: position matters more than label.
DELTA_EMPTY = 1.0
ALPHA = 0.75
BETA = 0.25


def sort_by_int_value(filepaths: list) -> list:
    """Sorts file paths by the (first) integer embedded in each path, e.g. task IDs."""
    filepath_ints = [int(re.search(r"\d+", filepath).group(0)) for filepath in filepaths]
    idx_sorted = np.argsort(np.array(filepath_ints))
    return np.array(filepaths)[idx_sorted].tolist()


def _load_json(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def group_annotation_files_by_stem(annotations_dir: str = ANNOTATIONS_DIR) -> dict:
    """
    Groups every annotation JSON in `annotations_dir` by its source audio
    file's stem, so recordings labeled by more than one annotator end up
    together.

    Args:
        annotations_dir: Directory of Label Studio annotation export JSONs.

    Returns:
        dict mapping audio stem -> list of annotation JSON paths, in
        (task-ID-sorted) file order.
    """
    stem_to_paths = {}
    for json_path in sort_by_int_value(glob.glob(os.path.join(annotations_dir, "*"))):
        annotation = _load_json(json_path)
        stem = Path(annotation["task"]["data"]["audio"]).stem
        stem_to_paths.setdefault(stem, []).append(json_path)
    return stem_to_paths


def select_double_annotated_pairs(stem_to_paths: dict, required_count: int = REQUIRED_ANNOTATOR_COUNT) -> list:
    """Filters down to audio stems annotated by exactly `required_count` annotators."""
    return [paths for paths in stem_to_paths.values() if len(paths) == required_count]


def resolve_annotator_alias(email: str) -> str:
    """Maps an annotator's Label Studio account email to their short display alias."""
    return ANNOTATOR_ALIASES.get(email, DEFAULT_ANNOTATOR_ALIAS)


def extract_annotation_segments(annotation: dict):
    """
    Extracts every recognized (start, end, label) region from one Label
    Studio annotation, plus the file's original audio duration.

    Unrecognized `from_name` entries are skipped rather than silently
    reusing whichever label was last seen (a bug in the original version,
    which could mislabel a segment -- or crash with NameError if the very
    first result was unrecognized).

    Args:
        annotation: Parsed Label Studio annotation JSON.

    Returns:
        (segments, original_length): `segments` is a list of
        (start, end, label) tuples; `original_length` is the recording's
        full duration in seconds.

    Raises:
        ValueError: If no result carried an `original_length` field.
    """
    segments = []
    original_length = None

    for result in annotation["result"]:
        if result["from_name"] == "label":
            label = result["value"]["labels"][0]
        elif result["from_name"] == "sentiment":
            label = result["value"]["choices"][0]
        else:
            continue

        segments.append((result["value"]["start"], result["value"]["end"], label))
        if "original_length" in result:
            original_length = result["original_length"]

    if original_length is None:
        raise ValueError("Could not determine `original_length` from this annotation's results.")

    return segments, original_length


def build_continuum(paired_filepaths: list):
    """
    Builds one `Continuum` spanning every double-annotated recording,
    offsetting each recording's segments by the running total duration so
    they occupy distinct, non-overlapping regions of the shared timeline.

    Args:
        paired_filepaths: List of (annotation_path_1, annotation_path_2)
            pairs, e.g. from `select_double_annotated_pairs`.

    Returns:
        Populated `pyannote.core` `Continuum`.
    """
    from pyannote.core import Segment
    from pygamma_agreement import Continuum

    continuum = Continuum()
    prev_end_time = 0.0

    for annotation_path_1, annotation_path_2 in paired_filepaths:
        annotation_1 = _load_json(annotation_path_1)
        annotation_2 = _load_json(annotation_path_2)

        alias_1 = resolve_annotator_alias(annotation_1["completed_by"]["email"])
        alias_2 = resolve_annotator_alias(annotation_2["completed_by"]["email"])

        segments_1, _ = extract_annotation_segments(annotation_1)
        segments_2, original_length = extract_annotation_segments(annotation_2)

        for start, end, label in segments_1:
            continuum.add(alias_1, Segment(start + prev_end_time, end + prev_end_time), label)
        for start, end, label in segments_2:
            continuum.add(alias_2, Segment(start + prev_end_time, end + prev_end_time), label)

        # Both annotators labeled the same recording, so their original_length
        # should agree; the second annotation's value is used (matching the
        # original implementation's behavior).
        prev_end_time += original_length + FLOAT_EPSILON

    return continuum


def compute_soft_gamma_agreement(annotations_dir: str = ANNOTATIONS_DIR,
                                  delta_empty: float = DELTA_EMPTY, alpha: float = ALPHA, beta: float = BETA) -> float:
    """
    Computes soft-gamma inter-annotator agreement across every recording
    annotated by exactly two annotators.

    Args:
        annotations_dir: Directory of Label Studio annotation export JSONs.
        delta_empty: CombinedCategoricalDissimilarity's empty-segment penalty.
        alpha: Position-dissimilarity weight.
        beta: Label-dissimilarity weight.

    Returns:
        Soft-gamma agreement score.
    """
    import pygamma_agreement as pa

    stem_to_paths = group_annotation_files_by_stem(annotations_dir)
    paired_filepaths = select_double_annotated_pairs(stem_to_paths)
    if not paired_filepaths:
        raise ValueError(f"No recordings annotated by exactly {REQUIRED_ANNOTATOR_COUNT} annotators found in {annotations_dir!r}.")

    continuum = build_continuum(paired_filepaths)
    dissimilarity = pa.CombinedCategoricalDissimilarity(delta_empty=delta_empty, alpha=alpha, beta=beta)
    gamma_results = continuum.compute_gamma(dissimilarity, soft=True)
    return gamma_results.gamma


def main():
    """Computes soft-gamma agreement and prints/saves the result."""
    parser = argparse.ArgumentParser(
        description="Compute soft-gamma inter-annotator agreement across double-annotated recordings.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python soft_gamma_agreement.py
  python soft_gamma_agreement.py --annotations-dir ../../data/bronze/annotations \\
      --output-path ../../reports/gamma_agreement.json
        """,
    )
    parser.add_argument("--annotations-dir", default=ANNOTATIONS_DIR, help="Directory of annotation export JSONs")
    parser.add_argument("--delta-empty", type=float, default=DELTA_EMPTY)
    parser.add_argument("--alpha", type=float, default=ALPHA, help="Position-dissimilarity weight")
    parser.add_argument("--beta", type=float, default=BETA, help="Label-dissimilarity weight")
    parser.add_argument("--output-path", default=None, help="Where to save the gamma score as JSON; if omitted, only printed")
    args = parser.parse_args()

    gamma = compute_soft_gamma_agreement(args.annotations_dir, args.delta_empty, args.alpha, args.beta)
    print(f"Soft-gamma agreement: {gamma:.4f}")

    if args.output_path:
        Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_path, "w") as f:
            json.dump({"soft_gamma_agreement": gamma}, f, indent=2)
        print(f"Saved result to {args.output_path}")


if __name__ == "__main__":
    main()
