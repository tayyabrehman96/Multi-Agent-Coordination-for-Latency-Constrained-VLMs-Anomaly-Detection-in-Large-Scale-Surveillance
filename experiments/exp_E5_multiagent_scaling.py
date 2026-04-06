#!/usr/bin/env python3
"""E5: Multi-stream / multi-agent scaling — see table_scaling_streams.csv."""
import subprocess
import sys
from _paths import repo_root, code_dir

if __name__ == "__main__":
    root = repo_root()
    script = code_dir() / "multi_agent_benchmark.py"
    if not script.is_file():
        sys.exit(f"Missing {script}")
    subprocess.check_call([sys.executable, str(script)], cwd=str(root))
