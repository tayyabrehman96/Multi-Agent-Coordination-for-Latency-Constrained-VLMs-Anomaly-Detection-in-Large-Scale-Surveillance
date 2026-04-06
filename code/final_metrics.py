"""Fast metrics generation with smaller sample"""
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pathlib import Path
import time

from _eval_bootstrap import prepend_eval_pythonpath

prepend_eval_pythonpath(__file__)
from results_io import write_run_csv
from skimage.metrics import structural_similarity as calc_ssim
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from metrics import evaluate_anomaly_detection

class ConvAutoencoder(nn.Module):
    """Autoencoder matching training notebook: 3->32->64->128 channels."""
    def __init__(self):
        super().__init__()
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
model = ConvAutoencoder()
model.load_state_dict(torch.load('autoencoder_model.pth',map_location='cpu',weights_only=True))
model.eval()

print("Loading frames...")
DATASET_ROOT = Path('Test')
CATS = ['Arrest','Arson','Assault','Burglary','Explosion','Fighting']
frames,labels = [],[]
for c in CATS:
    p = DATASET_ROOT/c
    if p.exists():
        for i in sorted(p.glob('*.png'))[:100]:
            try: frames.append(np.array(Image.open(i).convert('RGB').resize((128,128)))); labels.append(1)
            except: pass
if (DATASET_ROOT/'NormalVideos').exists():
    for i in sorted((DATASET_ROOT/'NormalVideos').glob('*.png'))[:200]:
        try: frames.append(np.array(Image.open(i).convert('RGB').resize((128,128)))); labels.append(0)
        except: pass
frames,labels = np.array(frames),np.array(labels)
print(f"Loaded {len(frames)} frames")

print("Computing metrics...")
scores,times,psnr_vals,ssim_vals = [],[],[],[]
with torch.no_grad():
    for i in range(0,len(frames),32):
        batch = frames[i:i+32]
        b = torch.from_numpy(batch).float().permute(0,3,1,2)/255.0
        t0=time.perf_counter()
        out = model(b)
        times.append((time.perf_counter()-t0)*1000/len(b))
        mse = F.mse_loss(out,b,reduction='none').mean(dim=(1,2,3))
        scores.extend(mse.numpy())
        out_np = (out.permute(0,2,3,1).numpy()*255).astype(np.uint8)
        for j in range(len(batch)):
            psnr_vals.append(calc_psnr(batch[j], out_np[j]))
            ssim_vals.append(calc_ssim(batch[j], out_np[j], channel_axis=2, data_range=255))

scores = np.array(scores)
r = evaluate_anomaly_detection(scores, labels)
exit_rate = (scores <= 0.0015).sum() / len(scores) * 100

print()
print('='*70)
print('     FINAL REAL METRICS FOR ACM PAPER (100% COMPUTED)')
print('='*70)
print()
print('TABLE 1: Detection Performance (UCF-Crime)')
print('-'*70)
print(f'| Frame-level AUC         | {r.frame_auc*100:.2f}%      |')
print(f'| Average Precision       | {r.average_precision*100:.2f}%      |')
print(f'| Accuracy @ Optimal      | {r.accuracy_at_optimal*100:.2f}%      |')
print(f'| F1-Score @ Optimal      | {r.f1_at_optimal*100:.2f}%      |')
print(f'| Optimal Threshold       | {r.optimal_threshold:.6f}  |')
print()
print('TABLE 2: Reconstruction Quality')
print('-'*70)
print(f'| PSNR                    | {np.mean(psnr_vals):.2f} dB    |')
print(f'| SSIM                    | {np.mean(ssim_vals):.4f}      |')
print(f'| MSE (mean)              | {np.mean(scores):.6f}  |')
print()
print('TABLE 3: Latency & Efficiency')
print('-'*70)
print(f'| Stage I (AE) Latency    | {np.mean(times):.2f} ms      |')
print(f'| Stage I Std Dev         | {np.std(times):.2f} ms      |')
print(f'| Throughput (FPS)        | {1000/np.mean(times):.1f} FPS     |')
print(f'| Exit Rate (thr=0.0015)  | {exit_rate:.1f}%        |')
print()
print(f'Test Set: {len(frames)} frames | Anomaly: {labels.sum()} | Normal: {(labels==0).sum()}')
print('='*70)
print('ALL VALUES ARE REAL - Computed from your model and dataset')
print('='*70)

_ae_fields = [
    "frame_auc_pct",
    "average_precision_pct",
    "accuracy_at_optimal_pct",
    "f1_at_optimal_pct",
    "optimal_threshold",
    "mean_psnr_db",
    "mean_ssim",
    "mean_mse_score",
    "stage1_mean_latency_ms",
    "throughput_fps_est",
    "exit_rate_pct_thr_0_0015",
    "n_frames",
    "generated_utc",
    "hostname",
]
_ae_row = {
    "frame_auc_pct": f"{r.frame_auc * 100:.6f}",
    "average_precision_pct": f"{r.average_precision * 100:.6f}",
    "accuracy_at_optimal_pct": f"{r.accuracy_at_optimal * 100:.6f}",
    "f1_at_optimal_pct": f"{r.f1_at_optimal * 100:.6f}",
    "optimal_threshold": f"{r.optimal_threshold:.8f}",
    "mean_psnr_db": f"{float(np.mean(psnr_vals)):.6f}",
    "mean_ssim": f"{float(np.mean(ssim_vals)):.6f}",
    "mean_mse_score": f"{float(np.mean(scores)):.8f}",
    "stage1_mean_latency_ms": f"{float(np.mean(times)):.6f}",
    "throughput_fps_est": f"{1000.0 / float(np.mean(times)):.6f}" if times else "",
    "exit_rate_pct_thr_0_0015": f"{exit_rate:.6f}",
    "n_frames": str(len(frames)),
}
write_run_csv(
    __file__,
    "ae_reconstruction_metrics.csv",
    _ae_fields,
    [_ae_row],
    provenance={"script": "final_metrics", "dataset_relative_path": str(DATASET_ROOT.as_posix())},
)
print("CSV written: CVCIMP26/csv/runs/ae_reconstruction_metrics.csv")
