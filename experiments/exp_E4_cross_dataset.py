#!/usr/bin/env python3
"""E4: Cross-dataset evaluation — see table_cross_dataset.csv."""
import subprocess
import sys
from _paths import repo_root, code_dir

if __name__ == "__main__":
    root = repo_root()
    script = code_dir() / "cross_dataset_evaluation.py"
    if not script.is_file():
        sys.exit(f"Missing {script}")
    subprocess.check_call([sys.executable, str(script)], cwd=str(root))
