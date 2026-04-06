"""Write machine-generated evaluation CSVs under csv/runs/.

Works in two layouts:
- **Monorepo:** ``results_io.py`` next to ``CVCIMP26/`` (e.g. CVC26 root); bundle is ``CVCIMP26/``.
- **Standalone:** ``results_io.py`` at the bundle root (same folder as ``code/`` and ``csv/``).
"""

from __future__ import annotations

import csv
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def bundle_root_from_script(script_file: str) -> Path:
    """Directory containing ``code/`` and ``csv/manifests/`` (the evaluation bundle)."""
    p = Path(script_file).resolve()
    parent = p.parent
    if parent.name == "code":
        bundle = parent.parent
        if (bundle / "csv" / "manifests").exists():
            return bundle
    if (parent / "CVCIMP26" / "csv" / "manifests").exists():
        return parent / "CVCIMP26"
    if (parent / "csv" / "manifests").exists() and (parent / "code").is_dir():
        return parent
    raise FileNotFoundError(
        f"Cannot locate evaluation bundle (code/ + csv/manifests/) for {script_file!r}"
    )


def default_runs_dir(script_file: str) -> Path:
    d = bundle_root_from_script(script_file) / "csv" / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def attach_run_provenance(
    rows: List[Dict[str, Any]], extra: Optional[Dict[str, Any]] = None
) -> None:
    meta = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hostname": platform.node(),
    }
    if extra:
        meta.update({k: v for k, v in extra.items() if v is not None})
    for r in rows:
        for k, v in meta.items():
            r.setdefault(k, v)


def write_run_csv(
    script_file: str,
    filename: str,
    fieldnames: List[str],
    rows: Iterable[Dict[str, Any]],
    *,
    provenance: Optional[Dict[str, Any]] = None,
    out_dir: Optional[Path] = None,
) -> Path:
    rows_list = [dict(r) for r in rows]
    attach_run_provenance(rows_list, provenance)
    for r in rows_list:
        for k in fieldnames:
            if k not in r:
                r[k] = ""
    outp = (out_dir or default_runs_dir(script_file)) / filename
    outp.parent.mkdir(parents=True, exist_ok=True)
    with outp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows_list)
    print(f"[results_io] Wrote {outp} ({len(rows_list)} row(s))")
    return outp
