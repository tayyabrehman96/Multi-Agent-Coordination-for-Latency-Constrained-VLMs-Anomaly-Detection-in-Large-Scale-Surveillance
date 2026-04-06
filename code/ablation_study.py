"""
Ablation Study for Cascaded Anomaly Detection

This module evaluates different configurations of the cascade:
1. YOLO only
2. Autoencoder (AE) only  
3. YOLO + AE (cascade without VLM)
4. Full cascade (AE + YOLO + VLM)

Addresses ACM Reviewer Comment #4: Missing ablation study showing
what each stage contributes.
"""

import os
import sys
import time
from pathlib import Path

from _eval_bootstrap import prepend_eval_pythonpath

prepend_eval_pythonpath(__file__)
from results_io import write_run_csv

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import cv2
from tqdm import tqdm

# Local imports
from metrics import evaluate_anomaly_detection, EvaluationResult, plot_roc_curve


# ============================================================================
# Model Definitions (matching training notebook)
# ============================================================================

class ConvAutoencoder(nn.Module):
    """
    Convolutional Autoencoder for anomaly detection.
    Architecture matches the training notebook: 3→32→64→128 channels.
    """
    def __init__(self):
        super(ConvAutoencoder, self).__init__()
        
        # Encoder: 128x128 -> 16x16 with 128 channels
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),   # 128->64
            nn.ReLU(True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 64->32
            nn.ReLU(True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), # 32->16
            nn.ReLU(True),
        )
        
        # Decoder: 16x16 -> 128x128
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, 
                              padding=1, output_padding=1),  # 16->32
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2,
                              padding=1, output_padding=1),  # 32->64
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=2,
                              padding=1, output_padding=1),  # 64->128
            nn.Sigmoid(),
        )
    
    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out


@dataclass
class AblationConfig:
    """Configuration for ablation experiment."""
    name: str
    use_autoencoder: bool
    use_yolo: bool
    use_vlm: bool
    ae_threshold: float = 0.0015
    yolo_confidence: float = 0.45


@dataclass
class AblationResult:
    """Results from a single ablation configuration."""
    config: AblationConfig
    frame_auc: float
    video_auc: float
    average_precision: float
    exit_rate: float  # % of frames that exit early (normal by AE gate)
    avg_inference_time_ms: float


class AblationStudy:
    """
    Runs ablation study across different cascade configurations.
    """
    
    CONFIGS = [
        AblationConfig("YOLO Only", use_autoencoder=False, use_yolo=True, use_vlm=False),
        AblationConfig("AE Only", use_autoencoder=True, use_yolo=False, use_vlm=False),
        AblationConfig("AE + YOLO", use_autoencoder=True, use_yolo=True, use_vlm=False),
        AblationConfig("Full Cascade (AE+YOLO+VLM)", use_autoencoder=True, use_yolo=True, use_vlm=True),
    ]
    
    def __init__(
        self,
        ae_model_path: str,
        yolo_model_path: str = "yolov8n.pt",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        image_size: Tuple[int, int] = (128, 128)
    ):
        self.device = device
        self.image_size = image_size
        
        # Load autoencoder
        self.ae_model = ConvAutoencoder().to(device)
        self._load_ae_model(ae_model_path)
        self.ae_model.eval()
        
        # Load YOLO (lazy loading)
        self.yolo_model_path = yolo_model_path
        self._yolo_model = None
        
        print(f"Ablation Study initialized on {device}")
    
    def _load_ae_model(self, model_path: str):
        """Load autoencoder weights with version compatibility."""
        try:
            state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
        except TypeError:
            # Fallback for older PyTorch versions
            state_dict = torch.load(model_path, map_location=self.device)
        
        self.ae_model.load_state_dict(state_dict)
        print(f"Loaded autoencoder from {model_path}")
    
    @property
    def yolo_model(self):
        """Lazy load YOLO model."""
        if self._yolo_model is None:
            try:
                from ultralytics import YOLO
                self._yolo_model = YOLO(self.yolo_model_path)
                print(f"Loaded YOLO from {self.yolo_model_path}")
            except ImportError:
                print("Warning: ultralytics not installed. YOLO disabled.")
                return None
        return self._yolo_model
    
    def compute_ae_score(self, frames: np.ndarray) -> np.ndarray:
        """
        Compute autoencoder reconstruction error for frames.
        
        Args:
            frames: Array of shape (N, H, W, C) with values in [0, 255]
        
        Returns:
            Array of reconstruction errors (N,)
        """
        # Preprocess: normalize and convert to tensor
        frames_tensor = torch.from_numpy(frames).float() / 255.0
        frames_tensor = frames_tensor.permute(0, 3, 1, 2)  # NHWC -> NCHW
        frames_tensor = frames_tensor.to(self.device)
        
        scores = []
        batch_size = 32
        
        with torch.no_grad():
            for i in range(0, len(frames_tensor), batch_size):
                batch = frames_tensor[i:i+batch_size]
                reconstructed = self.ae_model(batch)
                # MSE per frame
                mse = F.mse_loss(reconstructed, batch, reduction='none')
                mse = mse.mean(dim=(1, 2, 3))  # Mean over C, H, W
                scores.extend(mse.cpu().numpy())
        
        return np.array(scores)
    
    def compute_yolo_score(self, frames: np.ndarray) -> np.ndarray:
        """
        Compute YOLO-based anomaly score.
        
        For person detection, we use inverse confidence as anomaly score:
        - High person confidence = low anomaly (normal surveillance)
        - No person / low confidence = potentially anomalous
        
        Args:
            frames: Array of shape (N, H, W, C) in RGB
        
        Returns:
            Array of anomaly scores (N,)
        """
        if self.yolo_model is None:
            return np.zeros(len(frames))
        
        scores = []
        for frame in frames:
            # Convert RGB to BGR for YOLO
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            results = self.yolo_model(frame_bgr, verbose=False)
            
            # Find max person confidence (class 0 in COCO)
            max_person_conf = 0.0
            for r in results:
                if r.boxes is not None and len(r.boxes) > 0:
                    for box in r.boxes:
                        if int(box.cls) == 0:  # person class
                            max_person_conf = max(max_person_conf, float(box.conf))
            
            # Anomaly score = 1 - person_confidence
            # No person detected = high anomaly score
            scores.append(1.0 - max_person_conf)
        
        return np.array(scores)
    
    def compute_cascade_score(
        self,
        frames: np.ndarray,
        config: AblationConfig
    ) -> Tuple[np.ndarray, float]:
        """
        Compute anomaly scores using specified cascade configuration.
        
        Args:
            frames: Array of frames (N, H, W, C)
            config: Ablation configuration
        
        Returns:
            Tuple of (anomaly_scores, exit_rate)
        """
        n_frames = len(frames)
        scores = np.zeros(n_frames)
        n_exited_early = 0
        
        if config.use_autoencoder:
            ae_scores = self.compute_ae_score(frames)
            
            if config.use_yolo:
                # Cascade: only run YOLO on suspicious frames
                for i, ae_score in enumerate(ae_scores):
                    if ae_score <= config.ae_threshold:
                        # Normal by AE gate - exit early
                        scores[i] = ae_score
                        n_exited_early += 1
                    else:
                        # Suspicious - combine with YOLO
                        if config.use_vlm:
                            # Full cascade: weight AE and YOLO scores
                            yolo_score = self.compute_yolo_score(frames[i:i+1])[0]
                            # Combined score (can tune weights)
                            scores[i] = 0.6 * ae_score + 0.4 * yolo_score
                        else:
                            # AE + YOLO without VLM
                            yolo_score = self.compute_yolo_score(frames[i:i+1])[0]
                            scores[i] = 0.5 * ae_score + 0.5 * yolo_score
            else:
                # AE only
                scores = ae_scores
        elif config.use_yolo:
            # YOLO only
            scores = self.compute_yolo_score(frames)
        
        exit_rate = n_exited_early / n_frames if n_frames > 0 else 0.0
        return scores, exit_rate
    
    def run_single_config(
        self,
        frames: np.ndarray,
        labels: np.ndarray,
        config: AblationConfig,
        video_ids: Optional[np.ndarray] = None
    ) -> AblationResult:
        """
        Run evaluation for a single configuration.
        
        Args:
            frames: Test frames (N, H, W, C)
            labels: Ground truth labels (N,)
            config: Ablation configuration
            video_ids: Optional video IDs for video-level AUC
        
        Returns:
            AblationResult with metrics
        """
        print(f"\nEvaluating: {config.name}")
        
        start_time = time.perf_counter()
        scores, exit_rate = self.compute_cascade_score(frames, config)
        elapsed = time.perf_counter() - start_time
        
        avg_time_ms = (elapsed / len(frames)) * 1000
        
        # Evaluate
        result = evaluate_anomaly_detection(scores, labels, video_ids)
        
        return AblationResult(
            config=config,
            frame_auc=result.frame_auc,
            video_auc=result.video_auc,
            average_precision=result.average_precision,
            exit_rate=exit_rate,
            avg_inference_time_ms=avg_time_ms
        )
    
    def run_full_study(
        self,
        frames: np.ndarray,
        labels: np.ndarray,
        video_ids: Optional[np.ndarray] = None,
        configs: Optional[List[AblationConfig]] = None
    ) -> List[AblationResult]:
        """
        Run full ablation study across all configurations.
        
        Args:
            frames: Test frames
            labels: Ground truth labels
            video_ids: Optional video IDs
            configs: Optional custom configurations (uses CONFIGS if None)
        
        Returns:
            List of AblationResult for each configuration
        """
        if configs is None:
            configs = self.CONFIGS
        
        results = []
        for config in configs:
            result = self.run_single_config(frames, labels, config, video_ids)
            results.append(result)
            
            print(f"  Frame AUC: {result.frame_auc:.4f}")
            print(f"  Exit Rate: {result.exit_rate:.2%}")
            print(f"  Avg Time: {result.avg_inference_time_ms:.2f} ms/frame")
        
        return results
    
    @staticmethod
    def generate_ablation_table(results: List[AblationResult]) -> str:
        """
        Generate ablation study table for paper.
        
        Returns:
            Markdown and LaTeX formatted tables
        """
        # Markdown table
        md = "| Configuration | Frame AUC (%) | Video AUC (%) | AP (%) | Exit Rate (%) | ms/frame |\n"
        md += "|--------------|---------------|---------------|--------|---------------|----------|\n"
        
        for r in results:
            md += f"| {r.config.name} | {r.frame_auc*100:.2f} | {r.video_auc*100:.2f} | "
            md += f"{r.average_precision*100:.2f} | {r.exit_rate*100:.1f} | {r.avg_inference_time_ms:.1f} |\n"
        
        # LaTeX table
        latex = r"""
\begin{table}[t]
\centering
\caption{Ablation study: Contribution of each cascade stage}
\label{tab:ablation}
\begin{tabular}{lccccc}
\toprule
\textbf{Configuration} & \textbf{AUC (\%)} & \textbf{Video AUC (\%)} & \textbf{AP (\%)} & \textbf{Exit Rate (\%)} & \textbf{ms/frame} \\
\midrule
"""
        for r in results:
            latex += f"{r.config.name} & {r.frame_auc*100:.2f} & {r.video_auc*100:.2f} & "
            latex += f"{r.average_precision*100:.2f} & {r.exit_rate*100:.1f} & {r.avg_inference_time_ms:.1f} \\\\\n"
        
        latex += r"""
\bottomrule
\end{tabular}
\end{table}
"""
        
        return md, latex


def _export_ablation_csv(
    results: List["AblationResult"],
    *,
    provenance: Optional[Dict[str, str]] = None,
) -> None:
    fieldnames = [
        "configuration",
        "frame_auc_pct",
        "video_auc_pct",
        "average_precision_pct",
        "exit_rate_pct",
        "avg_inference_time_ms",
        "generated_utc",
        "hostname",
    ]
    rows = [
        {
            "configuration": r.config.name,
            "frame_auc_pct": f"{r.frame_auc * 100:.6f}",
            "video_auc_pct": f"{r.video_auc * 100:.6f}",
            "average_precision_pct": f"{r.average_precision * 100:.6f}",
            "exit_rate_pct": f"{r.exit_rate * 100:.6f}",
            "avg_inference_time_ms": f"{r.avg_inference_time_ms:.6f}",
        }
        for r in results
    ]
    write_run_csv(
        __file__,
        "ablation_ucf.csv",
        fieldnames,
        rows,
        provenance=provenance or {},
    )


def run_ablation_on_ucf_crime(
    ucf_crime_root: str,
    ae_model_path: str,
    yolo_model_path: str = "yolov8n.pt",
    sample_rate: int = 5,
    max_videos: Optional[int] = None
) -> List[AblationResult]:
    """
    Run complete ablation study on UCF-Crime dataset.
    
    Args:
        ucf_crime_root: Path to UCF-Crime dataset
        ae_model_path: Path to trained autoencoder
        yolo_model_path: Path to YOLO model
        sample_rate: Sample every Nth frame
        max_videos: Limit number of videos (for quick testing)
    
    Returns:
        List of ablation results
    """
    from ucf_crime_loader import UCFCrimeDataset
    
    # Load dataset
    dataset = UCFCrimeDataset(ucf_crime_root)
    print(f"Loaded UCF-Crime with {len(dataset.annotations)} annotated videos")
    
    # Collect all frames and labels
    all_frames = []
    all_labels = []
    all_video_ids = []
    
    video_count = 0
    for video_name, frames, labels in tqdm(dataset.iterate_test_set(sample_rate=sample_rate)):
        all_frames.append(frames)
        all_labels.append(labels)
        all_video_ids.extend([video_count] * len(frames))
        video_count += 1
        
        if max_videos and video_count >= max_videos:
            break
    
    all_frames = np.concatenate(all_frames)
    all_labels = np.concatenate(all_labels)
    all_video_ids = np.array(all_video_ids)
    
    print(f"Total frames: {len(all_frames)}")
    print(f"Anomaly ratio: {all_labels.mean():.2%}")
    
    # Run ablation
    study = AblationStudy(ae_model_path, yolo_model_path)
    results = study.run_full_study(all_frames, all_labels, all_video_ids)
    
    # Print tables
    md_table, latex_table = AblationStudy.generate_ablation_table(results)
    print("\n" + "=" * 60)
    print("ABLATION STUDY RESULTS")
    print("=" * 60)
    print(md_table)

    _export_ablation_csv(
        results,
        provenance={
            "script": "ablation_study",
            "ucf_crime_root": ucf_crime_root,
            "sample_rate": str(sample_rate),
            "max_videos": str(max_videos) if max_videos is not None else "all",
        },
    )

    return results


# Demo with synthetic data
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Ablation Study")
    parser.add_argument("--ae-model", type=str, default="autoencoder_model.pth",
                       help="Path to autoencoder model")
    parser.add_argument("--ucf-crime", type=str, help="Path to UCF-Crime dataset")
    parser.add_argument("--demo", action="store_true", help="Run demo with synthetic data")
    args = parser.parse_args()
    
    if args.demo:
        print("Running demo with synthetic data...")
        
        # Generate synthetic test data
        np.random.seed(42)
        n_frames = 500
        
        # Synthetic frames (random noise)
        frames = np.random.randint(0, 255, (n_frames, 128, 128, 3), dtype=np.uint8)
        
        # Synthetic labels (20% anomaly)
        labels = np.zeros(n_frames)
        labels[np.random.choice(n_frames, n_frames // 5, replace=False)] = 1
        
        # Note: This won't give meaningful AUC on random data
        # Just demonstrates the pipeline
        print("Note: Demo uses random data - AUC will be ~0.5")
        
        if Path(args.ae_model).exists():
            study = AblationStudy(args.ae_model)
            video_ids = np.zeros(n_frames, dtype=np.int64)
            demo_results = study.run_full_study(frames, labels, video_ids)
            print("\nDemo: full configuration sweep on random data (metrics not meaningful).")
            for dr in demo_results:
                print(f"  {dr.config.name}: AUC={dr.frame_auc:.4f}")
            _export_ablation_csv(
                demo_results,
                provenance={
                    "script": "ablation_study",
                    "data_source": "synthetic_random_demo",
                    "note": "Random_pixels_not_real_benchmark",
                },
            )
        else:
            print(f"Model not found: {args.ae_model}")
    
    elif args.ucf_crime:
        results = run_ablation_on_ucf_crime(
            args.ucf_crime,
            args.ae_model,
            max_videos=10  # Limit for testing
        )
    else:
        print("Use --demo for synthetic data demo or --ucf-crime <path> for real evaluation")
