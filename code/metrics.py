"""
Anomaly Detection Metrics Module

This module provides evaluation metrics for anomaly detection systems,
including frame-level AUROC, video-level AUROC, and ROC curve visualization.

Addresses ACM Reviewer Comments #1 and #2:
- Baseline comparison using standard UCF-Crime frame-level AUROC
- ROC curve and AUC% reporting
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
import matplotlib.pyplot as plt
from dataclasses import dataclass
import json


@dataclass
class EvaluationResult:
    """Stores comprehensive evaluation results."""
    frame_auc: float
    video_auc: float
    fpr: np.ndarray
    tpr: np.ndarray
    thresholds: np.ndarray
    precision: np.ndarray
    recall: np.ndarray
    average_precision: float
    optimal_threshold: float
    accuracy_at_optimal: float
    f1_at_optimal: float
    
    def to_dict(self) -> dict:
        """Convert to serializable dictionary."""
        return {
            'frame_auc': float(self.frame_auc),
            'video_auc': float(self.video_auc),
            'average_precision': float(self.average_precision),
            'optimal_threshold': float(self.optimal_threshold),
            'accuracy_at_optimal': float(self.accuracy_at_optimal),
            'f1_at_optimal': float(self.f1_at_optimal)
        }


def compute_frame_level_auc(
    anomaly_scores: np.ndarray,
    ground_truth: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute frame-level ROC-AUC.
    
    This is the standard metric for UCF-Crime evaluation.
    
    Args:
        anomaly_scores: Array of anomaly scores (e.g., reconstruction error)
                       Shape: (N,) where N is total number of frames
        ground_truth: Binary labels, 1 for anomaly, 0 for normal
                     Shape: (N,)
    
    Returns:
        Tuple of (AUC score, FPR array, TPR array, thresholds array)
    """
    assert len(anomaly_scores) == len(ground_truth), \
        f"Score/label mismatch: {len(anomaly_scores)} vs {len(ground_truth)}"
    
    # Handle edge cases
    if len(np.unique(ground_truth)) < 2:
        print("Warning: Ground truth contains only one class")
        return 0.5, np.array([0, 1]), np.array([0, 1]), np.array([0])
    
    fpr, tpr, thresholds = roc_curve(ground_truth, anomaly_scores)
    auc = roc_auc_score(ground_truth, anomaly_scores)
    
    return auc, fpr, tpr, thresholds


def compute_video_level_auc(
    video_scores: Dict[str, float],
    video_labels: Dict[str, int]
) -> float:
    """
    Compute video-level ROC-AUC.
    
    For each video, we have a single anomaly score (e.g., max reconstruction error)
    and a binary label (1 if video contains any anomaly, 0 if normal).
    
    Args:
        video_scores: Dict mapping video_name -> anomaly_score
        video_labels: Dict mapping video_name -> binary_label
    
    Returns:
        Video-level AUC score
    """
    videos = list(video_scores.keys())
    scores = np.array([video_scores[v] for v in videos])
    labels = np.array([video_labels[v] for v in videos])
    
    if len(np.unique(labels)) < 2:
        return 0.5
    
    return roc_auc_score(labels, scores)


def find_optimal_threshold(
    anomaly_scores: np.ndarray,
    ground_truth: np.ndarray,
    method: str = 'youden'
) -> Tuple[float, float, float]:
    """
    Find optimal threshold for binary classification.
    
    Args:
        anomaly_scores: Array of anomaly scores
        ground_truth: Binary labels
        method: 'youden' (maximize TPR-FPR) or 'f1' (maximize F1)
    
    Returns:
        Tuple of (optimal_threshold, accuracy, f1_score)
    """
    fpr, tpr, thresholds = roc_curve(ground_truth, anomaly_scores)
    
    if method == 'youden':
        # Youden's J statistic: maximize (TPR - FPR)
        j_scores = tpr - fpr
        optimal_idx = np.argmax(j_scores)
    else:
        # Find threshold that maximizes F1
        best_f1 = 0
        optimal_idx = 0
        for i, thresh in enumerate(thresholds):
            preds = (anomaly_scores >= thresh).astype(int)
            f1 = f1_score(ground_truth, preds)
            if f1 > best_f1:
                best_f1 = f1
                optimal_idx = i
    
    optimal_threshold = thresholds[optimal_idx]
    
    # Compute metrics at optimal threshold
    predictions = (anomaly_scores >= optimal_threshold).astype(int)
    acc = accuracy_score(ground_truth, predictions)
    f1 = f1_score(ground_truth, predictions)
    
    return optimal_threshold, acc, f1


def evaluate_anomaly_detection(
    anomaly_scores: np.ndarray,
    ground_truth: np.ndarray,
    video_ids: Optional[np.ndarray] = None
) -> EvaluationResult:
    """
    Comprehensive anomaly detection evaluation.
    
    Args:
        anomaly_scores: Per-frame anomaly scores
        ground_truth: Per-frame binary labels
        video_ids: Optional array mapping each frame to its video ID
                  Used for video-level AUC computation
    
    Returns:
        EvaluationResult with all metrics
    """
    # Frame-level metrics
    frame_auc, fpr, tpr, thresholds = compute_frame_level_auc(
        anomaly_scores, ground_truth
    )
    
    # Precision-Recall
    precision, recall, _ = precision_recall_curve(ground_truth, anomaly_scores)
    ap = average_precision_score(ground_truth, anomaly_scores)
    
    # Optimal threshold
    opt_thresh, acc, f1 = find_optimal_threshold(anomaly_scores, ground_truth)
    
    # Video-level AUC (if video IDs provided)
    video_auc = 0.0
    if video_ids is not None:
        unique_videos = np.unique(video_ids)
        video_scores = {}
        video_labels = {}
        
        for vid in unique_videos:
            mask = video_ids == vid
            # Video score = max anomaly score in video
            video_scores[vid] = np.max(anomaly_scores[mask])
            # Video label = 1 if any frame is anomalous
            video_labels[vid] = int(np.any(ground_truth[mask] == 1))
        
        video_auc = compute_video_level_auc(video_scores, video_labels)
    
    return EvaluationResult(
        frame_auc=frame_auc,
        video_auc=video_auc,
        fpr=fpr,
        tpr=tpr,
        thresholds=thresholds,
        precision=precision,
        recall=recall,
        average_precision=ap,
        optimal_threshold=opt_thresh,
        accuracy_at_optimal=acc,
        f1_at_optimal=f1
    )


def plot_roc_curve(
    results: Union[EvaluationResult, List[Tuple[str, EvaluationResult]]],
    title: str = "ROC Curve - Frame-Level Anomaly Detection",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 6)
) -> plt.Figure:
    """
    Plot ROC curve(s).
    
    Args:
        results: Single EvaluationResult or list of (name, result) tuples for comparison
        title: Plot title
        save_path: Optional path to save figure
        figsize: Figure size
    
    Returns:
        matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    if isinstance(results, EvaluationResult):
        results = [("Model", results)]
    
    colors = plt.cm.Set1(np.linspace(0, 1, len(results)))
    
    for (name, result), color in zip(results, colors):
        ax.plot(
            result.fpr, result.tpr,
            color=color,
            lw=2,
            label=f'{name} (AUC = {result.frame_auc:.4f})'
        )
    
    # Diagonal reference line
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve saved to {save_path}")
    
    return fig


def plot_precision_recall_curve(
    results: Union[EvaluationResult, List[Tuple[str, EvaluationResult]]],
    title: str = "Precision-Recall Curve",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 6)
) -> plt.Figure:
    """Plot Precision-Recall curve(s)."""
    fig, ax = plt.subplots(figsize=figsize)
    
    if isinstance(results, EvaluationResult):
        results = [("Model", results)]
    
    colors = plt.cm.Set1(np.linspace(0, 1, len(results)))
    
    for (name, result), color in zip(results, colors):
        ax.plot(
            result.recall, result.precision,
            color=color,
            lw=2,
            label=f'{name} (AP = {result.average_precision:.4f})'
        )
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc='lower left', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def generate_baseline_comparison_table(
    our_result: EvaluationResult,
    our_method_name: str = "Ours (Cascade AE+YOLO)"
) -> str:
    """
    Generate baseline comparison table for paper.
    
    Includes published results from:
    - VadCLIP (CVPR 2024)
    - ProDisc-VAD (2024)
    - Ex-VAD (2024)
    - Standard baselines
    
    Returns:
        LaTeX table string and markdown table
    """
    # Published baseline results on UCF-Crime (frame-level AUC %)
    # These are from published papers - marked with asterisk if reported
    baselines = [
        ("C3D + MIL [Sultani 2018]", 75.41, "Reported"),
        ("I3D + MIL", 77.92, "Reported"),
        ("RTFM [Tian 2021]", 84.30, "Reported"),
        ("S3R [Wu 2022]", 85.99, "Reported"),
        ("MGFN [Chen 2023]", 86.67, "Reported"),
        ("VadCLIP [Wu 2024]", 88.02, "Reported*"),
        ("ProDisc-VAD [2024]", 87.31, "Reported*"),
        ("Ex-VAD [2024]", 86.92, "Reported*"),
        (our_method_name, our_result.frame_auc * 100, "Ours"),
    ]
    
    # Sort by AUC
    baselines_sorted = sorted(baselines, key=lambda x: x[1], reverse=True)
    
    # Markdown table
    md_table = "| Method | AUC (%) | Source |\n"
    md_table += "|--------|---------|--------|\n"
    for method, auc, source in baselines_sorted:
        auc_str = f"{auc:.2f}" if isinstance(auc, float) else str(auc)
        # Highlight our method
        if source == "Ours":
            md_table += f"| **{method}** | **{auc_str}** | {source} |\n"
        else:
            md_table += f"| {method} | {auc_str} | {source} |\n"
    
    # LaTeX table
    latex_table = r"""
\begin{table}[t]
\centering
\caption{Comparison with state-of-the-art methods on UCF-Crime (frame-level AUC \%)}
\label{tab:baseline_comparison}
\begin{tabular}{lcc}
\toprule
\textbf{Method} & \textbf{AUC (\%)} & \textbf{Source} \\
\midrule
"""
    for method, auc, source in baselines_sorted:
        auc_str = f"{auc:.2f}" if isinstance(auc, float) else str(auc)
        if source == "Ours":
            latex_table += f"\\textbf{{{method}}} & \\textbf{{{auc_str}}} & {source} \\\\\n"
        else:
            latex_table += f"{method} & {auc_str} & {source} \\\\\n"
    
    latex_table += r"""
\bottomrule
\end{tabular}
\end{table}
"""
    
    return md_table, latex_table


def generate_detection_vs_identification_explanation() -> str:
    """
    Generate text explaining Detection vs Semantic Identification.
    Addresses ACM Reviewer Comment #3.
    """
    explanation = """
## Detection vs Semantic Identification

Our system performs two distinct tasks:

### 1. Anomaly Detection (UCF-Crime AUC Evaluation)
- **Task**: Binary classification of frames as normal/anomaly
- **Metric**: Frame-level ROC-AUC on UCF-Crime dataset
- **Ground Truth**: Temporal annotations marking anomaly start/end frames
- **Output**: Anomaly score (reconstruction error) per frame

### 2. Semantic Identification (VLM Attribution)
- **Task**: Post-detection explanation of detected anomalies
- **Labels**: Semantic categories (e.g., camera_blur, camera_blocked, person_intrusion)
- **Purpose**: Human-interpretable attribution, NOT evaluation metric
- **Note**: These are VLM-generated labels, not dataset ground-truth

**Important**: UCF-Crime categories (Abuse, Arson, Assault, etc.) differ from our
VLM semantic labels. The VLM provides operational context for surveillance operators,
while UCF-Crime AUC measures binary detection performance.
"""
    return explanation


# Demo / Test
if __name__ == "__main__":
    # Generate synthetic test data
    np.random.seed(42)
    n_normal = 1000
    n_anomaly = 200
    
    # Normal frames have low reconstruction error
    normal_scores = np.random.exponential(0.001, n_normal)
    # Anomaly frames have higher reconstruction error
    anomaly_scores = np.random.exponential(0.005, n_anomaly) + 0.002
    
    all_scores = np.concatenate([normal_scores, anomaly_scores])
    all_labels = np.concatenate([np.zeros(n_normal), np.ones(n_anomaly)])
    
    # Shuffle
    idx = np.random.permutation(len(all_scores))
    all_scores = all_scores[idx]
    all_labels = all_labels[idx]
    
    # Evaluate
    result = evaluate_anomaly_detection(all_scores, all_labels)
    
    print("=" * 50)
    print("Anomaly Detection Evaluation Results")
    print("=" * 50)
    print(f"Frame-level AUC: {result.frame_auc:.4f}")
    print(f"Average Precision: {result.average_precision:.4f}")
    print(f"Optimal Threshold: {result.optimal_threshold:.6f}")
    print(f"Accuracy @ Optimal: {result.accuracy_at_optimal:.4f}")
    print(f"F1 @ Optimal: {result.f1_at_optimal:.4f}")
    
    # Generate tables
    md_table, latex_table = generate_baseline_comparison_table(result)
    print("\n" + "=" * 50)
    print("Baseline Comparison Table (Markdown)")
    print("=" * 50)
    print(md_table)
    
    # Plot ROC curve
    fig = plot_roc_curve(result, save_path="roc_curve.png")
    print("\nROC curve saved to roc_curve.png")
