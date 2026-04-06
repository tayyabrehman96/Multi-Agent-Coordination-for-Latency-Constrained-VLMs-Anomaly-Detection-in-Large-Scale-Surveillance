#!/usr/bin/env python3
"""E6: AE reconstruction metrics (PSNR/SSIM sample) — see table_ae_training_summary.csv."""
import subprocess
import sys
from _paths import repo_root, code_dir

if __name__ == "__main__":
    root = repo_root()
    script = code_dir() / "final_metrics.py"
    if not script.is_file():
        sys.exit(f"Missing {script}")
    subprocess.check_call([sys.executable, str(script)], cwd=str(root))
