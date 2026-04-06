#!/usr/bin/env python3
"""
Run Complete Evaluation Pipeline
=================================

This script runs all evaluation components for the cascaded anomaly detection system.
It generates metrics, ablation results, and latency benchmarks for paper reporting.

Usage:
    python run_evaluation.py [OPTIONS]

Options:
    --data-dir PATH       Path to UCF-Crime Test directory (default: ./Test)
    --model PATH          Path to autoencoder weights (default: ./autoencoder_model.pth)
    --output-dir PATH     Directory for results (default: ./evaluation_results)
    --skip-ablation       Skip ablation study (faster)
    --skip-latency        Skip latency benchmark
    --demo                Run with synthetic data if no dataset available

Author: ACM23 Team
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json

import torch
import numpy as np

# Check for required modules
try:
    from metrics import evaluate_anomaly_detection, generate_baseline_comparison_table
    from ablation_study import AblationStudy, AblationConfig
    from latency_benchmark import LatencyBenchmark
except ImportError as e:
    print(f"Warning: Could not import evaluation modules: {e}")
    print("Some features may not be available.")


def print_header(title: str):
    """Print a formatted section header."""
    width = 60
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width + "\n")


def check_environment() -> Dict[str, bool]:
    """Check the evaluation environment and available resources."""
    env = {
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python_version": sys.version.split()[0],
        "pytorch_version": torch.__version__,
    }
    return env


def load_model(model_path: str, device: torch.device) -> Optional[torch.nn.Module]:
    """Load the autoencoder model."""
    from anomaly_dashboard import ConvAutoencoder
    
    model = ConvAutoencoder()
    
    if os.path.exists(model_path):
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        print(f"✓ Loaded model from {model_path}")
    else:
        print(f"✗ Model not found at {model_path}")
        return None
    
    model.to(device)
    model.eval()
    return model


def run_detection_evaluation(
    model: torch.nn.Module,
    data_dir: str,
    device: torch.device,
    demo_mode: bool = False
) -> Dict:
    """Run anomaly detection evaluation on UCF-Crime dataset."""
    print_header("ANOMALY DETECTION EVALUATION")
    
    if demo_mode or not os.path.exists(data_dir):
        print("Running in DEMO mode with synthetic data...")
        # Generate synthetic predictions for demonstration
        np.random.seed(42)
        n_samples = 500
        
        # Simulate anomaly scores (higher for anomalies)
        normal_scores = np.random.beta(2, 5, n_samples // 2)  # Lower scores
        anomaly_scores = np.random.beta(5, 2, n_samples // 2)  # Higher scores
        
        all_scores = np.concatenate([normal_scores, anomaly_scores])
        all_labels = np.concatenate([np.zeros(n_samples // 2), np.ones(n_samples // 2)])
        
        # Shuffle
        indices = np.random.permutation(n_samples)
        all_scores = all_scores[indices]
        all_labels = all_labels[indices]
        
        result = evaluate_anomaly_detection(all_scores.tolist(), all_labels.tolist())
        
        print("⚠ Note: These are DEMO results with synthetic data.")
        print("  For actual results, provide the UCF-Crime dataset.\n")
    else:
        # Real evaluation on UCF-Crime
        from ucf_crime_loader import UCFCrimeDataset
        from torch.utils.data import DataLoader
        from torchvision import transforms
        
        print(f"Loading data from {data_dir}...")
        
        transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
        ])
        
        dataset = UCFCrimeDataset(data_dir, transform=transform)
        loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
        
        all_scores = []
        all_labels = []
        
        print(f"Processing {len(dataset)} frames...")
        
        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(loader):
                images = images.to(device)
                reconstructions = model(images)
                
                # Compute MSE per image
                mse = torch.mean((images - reconstructions) ** 2, dim=[1, 2, 3])
                
                all_scores.extend(mse.cpu().numpy().tolist())
                all_labels.extend(labels.numpy().tolist())
                
                if (batch_idx + 1) % 10 == 0:
                    print(f"  Processed {(batch_idx + 1) * 32}/{len(dataset)} frames")
        
        result = evaluate_anomaly_detection(all_scores, all_labels)
    
    # Print results
    print("Detection Results:")
    print("-" * 40)
    print(f"  Frame-level AUC:     {result.frame_auc * 100:.2f}%")
    print(f"  Average Precision:   {result.average_precision * 100:.2f}%")
    print(f"  Optimal Threshold:   {result.optimal_threshold:.6f}")
    print(f"  Accuracy @ Optimal:  {result.accuracy_at_optimal * 100:.2f}%")
    print(f"  F1-Score @ Optimal:  {result.f1_at_optimal * 100:.2f}%")
    print(f"  Total Samples:       {result.num_samples}")
    
    return {
        "frame_auc": result.frame_auc,
        "average_precision": result.average_precision,
        "optimal_threshold": result.optimal_threshold,
        "accuracy": result.accuracy_at_optimal,
        "f1_score": result.f1_at_optimal,
        "num_samples": result.num_samples,
    }


def run_baseline_comparison() -> str:
    """Generate baseline comparison table."""
    print_header("BASELINE COMPARISON")
    
    table = generate_baseline_comparison_table()
    print(table)
    
    print("\nNote: Comparison methods are from published papers.")
    print("Our method prioritizes efficiency over maximum accuracy.")
    
    return table


def run_ablation_study(
    model_path: str,
    data_dir: str,
    device: torch.device,
    demo_mode: bool = False
) -> Dict:
    """Run ablation study on cascade configurations."""
    print_header("ABLATION STUDY")
    
    study = AblationStudy(
        ae_model_path=model_path if os.path.exists(model_path) else None,
        yolo_model='yolov8n.pt',
        device=device
    )
    
    # Run all configurations
    results = study.run_ablation(demo=demo_mode)
    
    # Print table
    print("\nAblation Results:")
    print("-" * 70)
    print(f"{'Configuration':<20} {'AUC':>10} {'Latency':>12} {'Early Exit':>12}")
    print("-" * 70)
    
    for config_name, metrics in results.items():
        auc_str = f"{metrics['auc'] * 100:.2f}%" if metrics['auc'] else "N/A"
        latency_str = f"{metrics['latency_ms']:.2f} ms" if metrics['latency_ms'] else "N/A"
        exit_str = f"{metrics['early_exit_rate'] * 100:.1f}%" if metrics['early_exit_rate'] else "N/A"
        
        print(f"{config_name:<20} {auc_str:>10} {latency_str:>12} {exit_str:>12}")
    
    print("-" * 70)
    
    return results


def run_latency_benchmark(
    model_path: str,
    device: torch.device,
    n_frames: int = 100
) -> Dict:
    """Run latency benchmark for each pipeline stage."""
    print_header("LATENCY BENCHMARK")
    
    benchmark = LatencyBenchmark(
        ae_model_path=model_path,
        yolo_model='yolov8n.pt',
        device=device
    )
    
    stats = benchmark.benchmark_all_stages(n_frames=n_frames)
    
    # Print results
    print(f"Latency Results (over {n_frames} frames):")
    print("-" * 60)
    print(f"{'Stage':<25} {'Mean':>10} {'Std':>10} {'FPS':>10}")
    print("-" * 60)
    
    for stage_name, stage_stats in stats.items():
        mean_str = f"{stage_stats.mean_ms:.2f} ms"
        std_str = f"{stage_stats.std_ms:.2f} ms"
        fps_str = f"{1000 / stage_stats.mean_ms:.1f}" if stage_stats.mean_ms > 0 else "N/A"
        
        print(f"{stage_name:<25} {mean_str:>10} {std_str:>10} {fps_str:>10}")
    
    print("-" * 60)
    
    # Convert to serializable dict
    return {
        name: {
            "mean_ms": s.mean_ms,
            "std_ms": s.std_ms,
            "min_ms": s.min_ms,
            "max_ms": s.max_ms,
            "fps": 1000 / s.mean_ms if s.mean_ms > 0 else 0
        }
        for name, s in stats.items()
    }


def save_results(results: Dict, output_dir: str):
    """Save all results to JSON file."""
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, "evaluation_results.json")
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n✓ Results saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Run complete evaluation pipeline for cascaded anomaly detection"
    )
    parser.add_argument(
        "--data-dir", 
        type=str, 
        default="./Test",
        help="Path to UCF-Crime Test directory"
    )
    parser.add_argument(
        "--model", 
        type=str, 
        default="./autoencoder_model.pth",
        help="Path to autoencoder model weights"
    )
    parser.add_argument(
        "--output-dir", 
        type=str, 
        default="./evaluation_results",
        help="Directory for output results"
    )
    parser.add_argument(
        "--skip-ablation", 
        action="store_true",
        help="Skip ablation study"
    )
    parser.add_argument(
        "--skip-latency", 
        action="store_true",
        help="Skip latency benchmark"
    )
    parser.add_argument(
        "--demo", 
        action="store_true",
        help="Run in demo mode with synthetic data"
    )
    
    args = parser.parse_args()
    
    # Print banner
    print("\n" + "=" * 60)
    print("  CASCADED ANOMALY DETECTION - EVALUATION PIPELINE")
    print("=" * 60)
    
    # Check environment
    env = check_environment()
    print(f"\nEnvironment:")
    print(f"  Python: {env['python_version']}")
    print(f"  PyTorch: {env['pytorch_version']}")
    print(f"  CUDA: {'Available (' + env['cuda_device'] + ')' if env['cuda_available'] else 'Not available'}")
    
    device = torch.device("cuda" if env['cuda_available'] else "cpu")
    print(f"  Device: {device}")
    
    # Load model
    model = load_model(args.model, device)
    
    results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "environment": env,
    }
    
    # Run evaluations
    if model is not None:
        results["detection"] = run_detection_evaluation(
            model, args.data_dir, device, args.demo
        )
    
    results["baseline_comparison"] = run_baseline_comparison()
    
    if not args.skip_ablation:
        results["ablation"] = run_ablation_study(
            args.model, args.data_dir, device, args.demo
        )
    
    if not args.skip_latency:
        results["latency"] = run_latency_benchmark(args.model, device)
    
    # Save results
    save_results(results, args.output_dir)
    
    # Summary
    print_header("SUMMARY")
    print("Evaluation complete!")
    print(f"\nKey metrics for paper:")
    if "detection" in results:
        print(f"  • Frame-level AUC: {results['detection']['frame_auc'] * 100:.2f}%")
    if "latency" in results and "autoencoder" in results["latency"]:
        print(f"  • AE Latency: {results['latency']['autoencoder']['mean_ms']:.2f} ms/frame")
    
    print(f"\nResults saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
