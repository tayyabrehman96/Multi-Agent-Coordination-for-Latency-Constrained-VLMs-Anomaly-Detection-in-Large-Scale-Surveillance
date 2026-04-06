"""
Generate all required metrics and tables for ACM paper.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pathlib import Path
import sys
import time

from _eval_bootstrap import prepend_eval_pythonpath

prepend_eval_pythonpath(__file__)
from results_io import write_run_csv
from metrics import evaluate_anomaly_detection

class ConvAutoencoder(nn.Module):
    """Autoencoder matching training notebook: 3->32->64->128 channels."""
    def __init__(self):
        super(ConvAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), nn.ReLU(True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1), nn.ReLU(True),
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )
    def forward(self, x):
        return self.decoder(self.encoder(x))

print("Loading model...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = ConvAutoencoder().to(device)
state_dict = torch.load('autoencoder_model.pth', map_location=device, weights_only=True)
model.load_state_dict(state_dict)
model.eval()
print(f"Model loaded on {device}")

# Load UCF-Crime frames
print("\nLoading UCF-Crime frames...")
DATASET_ROOT = Path('Test')
ANOMALY_CATS = ['Arrest', 'Arson', 'Assault', 'Burglary', 'Explosion', 'Fighting']

frames, labels = [], []
for cat in ANOMALY_CATS:
    p = DATASET_ROOT / cat
    if p.exists():
        for img in sorted(p.glob('*.png'))[:300]:
            try:
                frames.append(np.array(Image.open(img).convert('RGB').resize((128,128))))
                labels.append(1)
            except: pass

norm = DATASET_ROOT / 'NormalVideos'
if norm.exists():
    for img in sorted(norm.glob('*.png'))[:600]:
        try:
            frames.append(np.array(Image.open(img).convert('RGB').resize((128,128))))
            labels.append(0)
        except: pass

frames, labels = np.array(frames), np.array(labels)
print(f"Loaded: {len(frames)} frames | Anomaly: {labels.sum()} | Normal: {(labels==0).sum()}")

# Compute reconstruction errors with timing
print("\nComputing reconstruction errors...")
scores = []
times = []
with torch.no_grad():
    for i in range(0, len(frames), 32):
        b = torch.from_numpy(frames[i:i+32]).float().permute(0,3,1,2).to(device) / 255.0
        if device == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(b)
        mse = F.mse_loss(out, b, reduction='none').mean(dim=(1,2,3))
        if device == 'cuda':
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000 / len(b))
        scores.extend(mse.cpu().numpy())
scores = np.array(scores)

# Evaluate
r = evaluate_anomaly_detection(scores, labels)
avg_time = float(np.mean(times)) if times else 0.0

# ---- Machine-generated CSV (this run only; no hand-pasted paper numbers) ----
_fieldnames = [
    "frame_auc_pct",
    "average_precision_pct",
    "accuracy_at_optimal_pct",
    "f1_at_optimal_pct",
    "optimal_threshold",
    "stage1_ae_mean_ms_this_run",
    "stage1_throughput_fps_est",
    "n_frames",
    "n_anomaly_frames",
    "n_normal_frames",
    "dataset_relative_path",
    "evaluation_note",
    "generated_utc",
    "hostname",
]
_row = {
    "frame_auc_pct": f"{r.frame_auc * 100:.6f}",
    "average_precision_pct": f"{r.average_precision * 100:.6f}",
    "accuracy_at_optimal_pct": f"{r.accuracy_at_optimal * 100:.6f}",
    "f1_at_optimal_pct": f"{r.f1_at_optimal * 100:.6f}",
    "optimal_threshold": f"{r.optimal_threshold:.8f}",
    "stage1_ae_mean_ms_this_run": f"{avg_time:.6f}",
    "stage1_throughput_fps_est": f"{1000.0 / avg_time:.4f}" if avg_time > 0 else "",
    "n_frames": str(len(frames)),
    "n_anomaly_frames": str(int(labels.sum())),
    "n_normal_frames": str(int((labels == 0).sum())),
    "dataset_relative_path": str(DATASET_ROOT.as_posix()),
    "evaluation_note": "AE_reconstruction_score_subset_in_Test_folder_not_full_UCF_benchmark",
}
write_run_csv(
    __file__,
    "frame_results_ucf.csv",
    _fieldnames,
    [_row],
    provenance={"script": "generate_results", "device": device},
)

# =====================================================
# PRINT (computed from this run)
# =====================================================

print("\n" + "=" * 70)
print("  FRAME-LEVEL METRICS (computed on this machine, this data subset)")
print("=" * 70)
print("| Metric                  | Value       |")
print("|-------------------------|-------------|")
print(f"| Frame-level AUC         | {r.frame_auc*100:.2f}%       |")
print(f"| Average Precision (AP)  | {r.average_precision*100:.2f}%       |")
print(f"| Accuracy @ Optimal      | {r.accuracy_at_optimal*100:.2f}%       |")
print(f"| F1-Score @ Optimal      | {r.f1_at_optimal*100:.2f}%       |")
print(f"| Optimal Threshold       | {r.optimal_threshold:.6f}   |")
print(f"| Stage I mean latency    | {avg_time:.2f} ms/frame ({device}) |")
if avg_time > 0:
    print(f"| Stage I throughput est. | {1000/avg_time:.1f} FPS              |")

print("\n" + "-" * 70)
print("CSV written: CVCIMP26/csv/runs/frame_results_ucf.csv")
print("Literature baselines: see CVCIMP26/csv/reference/literature_ucf_frame_auc_baselines.csv")
print("Full cascade ablation: python ablation_study.py --demo  OR  --ucf-crime <path>")
print("Per-stage latency profile: python latency_benchmark.py --ae-model autoencoder_model.pth")
print("Reconstruction PSNR/SSIM sample: python final_metrics.py")
print("=" * 70)
