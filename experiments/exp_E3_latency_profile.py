#!/usr/bin/env python3
"""E3: Per-stage latency — see table_latency_stages.csv."""
import subprocess
import sys
from _paths import repo_root, code_dir

if __name__ == "__main__":
    root = repo_root()
    script = code_dir() / "latency_benchmark.py"
    if not script.is_file():
        sys.exit(f"Missing {script}")
    subprocess.check_call([sys.executable, str(script)], cwd=str(root))
