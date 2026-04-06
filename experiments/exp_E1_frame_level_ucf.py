#!/usr/bin/env python3
"""E1: UCF-Crime frame-level AE scoring — see table_frame_results_ucf.csv."""
import subprocess
import sys
from _paths import repo_root, code_dir

if __name__ == "__main__":
    root = repo_root()
    script = code_dir() / "generate_results.py"
    if not script.is_file():
        sys.exit(f"Missing {script}; copy code from repo into CVCIMP26/code/")
    subprocess.check_call([sys.executable, str(script)], cwd=str(root))
