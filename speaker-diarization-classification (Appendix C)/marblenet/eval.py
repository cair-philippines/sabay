"""
[3/4]
Evaluation, Threshold Derivation from CV logits

- Takes the pooled validation logits and labels saved by train.py, and finds the best student probability threshold using the PR curve.
- Two thresholds are computed and saved: Best F-2.5, Best F-1 scores.
- Both are written to a single threshold.json, and a PR curve plot is saved alongside it.

Sample run:
```
python evaluate.py \
    --logits_dir  models/marblenet/cv_logits \
    --output_dir  models/marblenet
    
Optional:
    --beta      2.5     Beta for F-beta score. Default: 2.5 (recall-weighted).
    --plot_title  "..."  Custom title for the PR curve plot.
```
"""

## Preamble
import argparse
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from sklearn.metrics import average_precision_score, precision_recall_curve

## Utility functions for loading and upsampling
def load_logits(logits_dir):
    """
    Load the pooled CV val logits and labels saved by train.py.
    Expects the .npy files of logits and labels.
    """
    logits_path = logits_dir / "cv_val_logits.npy"
    labels_path = logits_dir / "cv_val_labels.npy"
 
    if not logits_path.exists():
        raise FileNotFoundError(f"Logits file not found: {logits_path}\n"
                                f"Run train.py first.")
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}\n"
                                f"Run train.py first.")
 
    logits = np.load(logits_path)
    labels = np.load(labels_path)
    print(f"Loaded {len(labels):,} val frames @ 20ms from {logits_dir}")
    return logits, labels
 

def upsample_to_10ms(logits_20ms, labels_20ms):
    """
    Repeat each frame twice to go from 20ms to 10ms resolution.
    This matches the upsampling done in the notebook before threshold derivation.
    """
    logits_10ms = np.repeat(logits_20ms, repeats=2, axis=0)
    labels_10ms = np.repeat(labels_20ms, repeats=2, axis=0)
    print(f"Upsampled to {len(labels_10ms):,} frames @ 10ms.")
    return logits_10ms, labels_10ms

## Softmax to get student probs
def to_student_probs(logits):
    """
    Apply numerically stable softmax and extract student (class 1) probabilities.
    Also returns binary student ground-truth for PR curve computation.
    """
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    student_probs = probs[:, 1]
    return student_probs

def find_best_threshold(
    student_probs,
    student_true,
    beta):
    """
    Compute the PR curve and find the best threshold under two criteria:
        1. Best F-beta (default beta=2.5, weights recall more than precision)
        2. Best F-1 (balanced precision and recall)
    Returns a dict with all metrics needed for threshold.json.
    """
    pr_auc = average_precision_score(student_true, student_probs)
    precision_arr, recall_arr, thresholds_arr = precision_recall_curve(student_true, student_probs)
    
    precision = precision_arr[:-1]
    recall    = recall_arr[:-1]
 
    # F-beta (in this case, F-2.5)
    beta2  = beta ** 2
    f_beta = ((1 + beta2) * precision * recall / (beta2 * precision + recall + 1e-8))
 
    # F-1
    f1 = (2 * precision * recall / (precision + recall + 1e-8))
 
    # Best F-beta operating point
    best_idx_fb = int(np.argmax(f_beta))
    best_threshold_fb = float(thresholds_arr[best_idx_fb])
    best_precision_fb = float(precision[best_idx_fb])
    best_recall_fb = float(recall[best_idx_fb])
    best_fbeta = float(f_beta[best_idx_fb])
 
    # Best F-1 operating point
    best_idx_f1       = int(np.argmax(f1))
    best_threshold_f1 = float(thresholds_arr[best_idx_f1])
    best_precision_f1 = float(precision[best_idx_f1])
    best_recall_f1    = float(recall[best_idx_f1])
    best_f1           = float(f1[best_idx_f1])
 
    prevalence = float(student_true.mean())
 
    print(f"\nCV Student PR-AUC @ 10ms: {pr_auc:.4f}")
    print(f"Student prevalence: {prevalence:.4f}")
    print(f"\n{'='*50}")
    print(f"Best threshold (F-{beta}): {best_threshold_fb:.4f}")
    print(f"   Precision: {best_precision_fb:.4f}")
    print(f"   Recall: {best_recall_fb:.4f}")
    print(f"   F-{beta} score: {best_fbeta:.4f}")
    print(f"{'='*50}")
    print(f"Best threshold (F-1): {best_threshold_f1:.4f}")
    print(f"   Precision: {best_precision_f1:.4f}")
    print(f"   Recall: {best_recall_f1:.4f}")
    print(f"   F-1 score: {best_f1:.4f}")
    print(f"{'='*50}")
 
    return {
        "pr_auc":         pr_auc,
        "prevalence":     prevalence,
        
        # F-beta threshold (for now, this is what infer.py will use)
        "threshold": best_threshold_fb,
        "beta": beta,
        "precision": best_precision_fb,
        "recall": best_recall_fb,
        f"f{beta}_score": best_fbeta,
        
        # F-1 threshold
        "f1_threshold":   best_threshold_f1,
        "f1_precision":   best_precision_f1,
        "f1_recall":      best_recall_f1,
        "f1_score":       best_f1,
        
        # For plot
        "_precision_arr":   precision_arr,
        "_recall_arr":      recall_arr,
        "_thresholds_arr":  thresholds_arr,
    }

## Plotting function
def plot_pr_curve(results, output_path, title):
    """
    Create a PR-AUC curve, marking both the F-beta and F-1 operating points.
    """
    precision_arr = results["_precision_arr"]
    recall_arr = results["_recall_arr"]
    pr_auc = results["pr_auc"]
    prevalence = results["prevalence"]
    beta = results["beta"]
 
    fig, ax = plt.subplots(figsize=(8, 6))
 
    # PR curve
    ax.plot(recall_arr, precision_arr, color="mediumpurple", lw=2, label=f"PR-AUC = {pr_auc:.4f}")
    ax.fill_between(recall_arr, precision_arr, alpha=0.15, color="mediumpurple")
 
    # F-beta operating point
    ax.scatter(
        [results["recall"]], [results["precision"]],
        s=80, color="maroon", zorder=5,
        label=(
            f"Best threshold (F-{beta}) = {results['threshold']:.4f}\n"
            f"Precision = {results['precision']:.4f}\n"
            f"Recall = {results['recall']:.4f}\n"
            f"F-{beta} = {results[f'f{beta}_score']:.4f}"
        ),
    )
 
    # F-1 operating point
    ax.scatter(
        [results["f1_recall"]], [results["f1_precision"]],
        s=80, color="teal", zorder=5,
        label=(
            f"Best threshold (F-1) = {results['f1_threshold']:.4f}\n"
            f"Precision = {results['f1_precision']:.4f}\n"
            f"Recall = {results['f1_recall']:.4f}\n"
            f"F-1 = {results['f1_score']:.4f}"
        ),
    )
 
    # Baseline
    ax.axhline(prevalence, linestyle="--", color="black", linewidth=1.5, label=f"Baseline (prevalence) = {prevalence:.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1, 1))
    ax.grid(True, alpha=0.3)
 
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPR curve plot saved to: {output_path}")

## Save threshold in a json file
def save_threshold(results: dict, output_path: Path):
    """
    Write threshold.json — strips the internal plotting arrays before saving.
    This file is the direct input to infer.py via --threshold_json.
    """
    to_save = {k: v for k, v in results.items() if not k.startswith("_")}
    with open(output_path, "w") as f:
        json.dump(to_save, f, indent=2)
    print(f"Threshold JSON saved to : {output_path}")
 
 
## Main Function
def parse_args():
    parser = argparse.ArgumentParser(description="Derive best student probability threshold from CV logits.")
    parser.add_argument("--logits_dir", required=True,
                        help="Directory containing cv_val_logits.npy and cv_val_labels.npy "
                             "(produced by train.py).")
    parser.add_argument("--output_dir", required=True,
                        help="Directory to write threshold.json and pr_curve_cv.png.")
    parser.add_argument("--beta",       type=float, default=1.0,
                        help="Beta for F-beta threshold selection. Default: 1.0.")
    parser.add_argument("--plot_title", default="Student PR curve @ 10ms — cross-validated",
                        help="Title for the PR curve plot.")
    return parser.parse_args()

def main():
    args = parse_args()
 
    logits_dir = Path(args.logits_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
 
    # 1. Load logits, upsample
    logits_20ms, labels_20ms = load_logits(logits_dir)
    logits_10ms, labels_10ms = upsample_to_10ms(logits_20ms, labels_20ms)
 
    # 2. Softmax -> student probs
    student_probs = to_student_probs(logits_10ms)
    student_true  = (labels_10ms == 1).astype(int)
 
    # 3. PR-AUC curve and thresholding
    results = find_best_threshold(student_probs, student_true, beta=args.beta)
 
    # 4. Plot and save
    plot_path = output_dir / "pr_curve_cv.png"
    plot_pr_curve(results, plot_path, title=args.plot_title)
 
    # 5. Save thresholding.json
    threshold_path = output_dir / "threshold.json"
    save_threshold(results, threshold_path)
 
    print(f"\n{'='*60}")
    print(f"Evaluation complete.")
    print(f"Primary threshold (F-{args.beta}): {results['threshold']:.4f}")
    print(f"Reference threshold (F-1)   : {results['f1_threshold']:.4f}")
    print(f"\nNext step:")
    print(f"python infer.py --threshold_json {threshold_path} ...")
    print(f"{'='*60}")
 
 
if __name__ == "__main__":
    main()
 



