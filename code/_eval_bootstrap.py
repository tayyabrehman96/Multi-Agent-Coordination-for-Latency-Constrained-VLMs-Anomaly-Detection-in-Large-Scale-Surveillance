"""Insert the directory that contains results_io.py onto sys.path (no other deps)."""
from __future__ import annotations

import sys
from pathlib import Path


def prepend_eval_pythonpath(script_file: str) -> Path:
    """Support monorepo (CVC26 + CVCIMP26/) and standalone (this repo = bundle root)."""
    p = Path(script_file).resolve()
    parent = p.parent
    candidates: list[Path] = []
    if parent.name == "code":
        b = parent.parent
        candidates.extend([b, b.parent])
    elif (parent / "CVCIMP26" / "csv" / "manifests").exists():
        candidates.extend([parent, parent / "CVCIMP26"])
    else:
        candidates.extend([parent, parent.parent])
    seen: set[Path] = set()
    for root in candidates:
        r = root.resolve()
        if r in seen:
            continue
        seen.add(r)
        if (r / "results_io.py").is_file():
            rs = str(r)
            if rs not in sys.path:
                sys.path.insert(0, rs)
            return r
    raise FileNotFoundError(
        f"Could not find results_io.py on path for script {script_file!r}. "
        "Expected monorepo layout (results_io next to CVCIMP26/) or standalone bundle with results_io at repo root."
    )
