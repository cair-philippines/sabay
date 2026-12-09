"""
User Acceptance Testing (UAT) Analysis

Runs a one-sided Wilcoxon signed-rank test (pre-test < post-test) per survey
topic for one UAT batch, and saves the results to a CSV report.

Usage:
    python uat.py 1
"""
import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

TOPICS = [
    "Easiness of Administration",
    "Cost-efficiency",
    "Time-efficiency",
    "Understandability of Instructions",
    "Enjoyability of Test",
    "Rapport-building",
    "Alignment with Grade Demographic",
    "End Goal Alignment",
    "Cultural and Technological Alignment",
    "Sense of Fulfillment",
]


def prepare_data(uat_number: int):
    """
    Loads one UAT batch's pre-test/post-test survey CSVs.

    Args:
        uat_number: UAT batch number.

    Returns:
        x: Pre-test topic scores (DataFrame), or None if the batch doesn't exist.
        y: Post-test topic scores (DataFrame), or None if the batch doesn't exist.
        tests_done_overall: dict of {DepEd test name: number of participants who took it}.
    """
    file_dir = f"../data/bronze/uat/{uat_number}/*"
    files = glob.glob(file_dir)
    if not files:
        return None, None, None

    pretest_files = [f for f in files if re.search("Pre-Test", f)]
    posttest_files = [f for f in files if f not in pretest_files]
    if len(pretest_files) != 1 or len(posttest_files) != 1:
        raise ValueError(
            f"Expected exactly one Pre-Test and one Post-Test file in {file_dir!r}, found "
            f"{len(pretest_files)} pre-test and {len(posttest_files)} post-test file(s)."
        )

    df_pretest = pd.read_csv(pretest_files[0])
    df_posttest = pd.read_csv(posttest_files[0])

    tests_done_overall = {}
    for test in df_pretest.iloc[:, 5].unique():
        if pd.isna(test):
            continue
        for sample in test.split(", "):
            tests_done_overall[sample] = tests_done_overall.get(sample, 0) + 1

    x = df_pretest.iloc[:, 6:6 + len(TOPICS)]
    y = df_posttest.iloc[:, 4:4 + len(TOPICS)]
    if x.shape[1] != len(TOPICS) or y.shape[1] != len(TOPICS):
        raise ValueError(
            f"Expected {len(TOPICS)} topic columns; got {x.shape[1]} in the pre-test file "
            f"and {y.shape[1]} in the post-test file. Check the CSV column layout."
        )

    return x, y, tests_done_overall


def generate_statistical_results(x: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
    """
    Runs a one-sided Wilcoxon signed-rank test (pre-test < post-test) per topic.

    Args:
        x: Pre-test topic scores.
        y: Post-test topic scores.

    Returns:
        DataFrame indexed by ["statistic", "p-value"], one column per topic.
    """
    df_stats = pd.DataFrame(columns=TOPICS, index=["statistic", "p-value"])
    for x_col, y_col, topic in zip(x, y, TOPICS):
        statistic, p_value = wilcoxon(x.loc[:, x_col], y.loc[:, y_col], alternative="less")
        df_stats.loc["statistic", topic] = statistic
        df_stats.loc["p-value", topic] = p_value
    return df_stats


def save_statistical_results(uat_number: int, df_stats: pd.DataFrame) -> None:
    """
    Saves the statistical results to ../reports/uat/<uat_number>/UAT_Results.csv.

    Args:
        uat_number: UAT batch number.
        df_stats: Statistical results DataFrame.
    """
    folder_path = Path(f"../reports/uat/{uat_number}")
    folder_path.mkdir(parents=True, exist_ok=True)
    output_path = folder_path / "UAT_Results.csv"
    df_stats.to_csv(output_path)
    print(f"Saved statistical results to {output_path}")


def main():
    """Runs UAT pre/post statistical analysis for one batch and saves the results."""
    parser = argparse.ArgumentParser(
        description="Process UAT batch n (where n is any integer).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python uat.py 1
        """,
    )
    parser.add_argument("uat_number", type=int, help="UAT batch to be processed")
    args = parser.parse_args()

    x, y, tests_done = prepare_data(args.uat_number)
    if x is None or y is None:
        raise FileNotFoundError(f"No existing UAT batch #{args.uat_number}.")

    print(f"Tests taken by participants: {tests_done}")
    df_stats = generate_statistical_results(x, y)
    save_statistical_results(args.uat_number, df_stats)
    print("Finished UAT processing!")


if __name__ == "__main__":
    main()
