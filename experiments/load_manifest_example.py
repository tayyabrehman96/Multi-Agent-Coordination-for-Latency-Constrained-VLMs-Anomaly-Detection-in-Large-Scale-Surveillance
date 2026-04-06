#!/usr/bin/env python3
"""Load a dataset manifest template (no video I/O)."""
import csv
import os
import sys
from pathlib import Path

from _paths import bundle_root


def main() -> int:
    manifest = (
        bundle_root() / "csv" / "manifests" / "ucf_crime_manifest.template.csv"
    )
    data_root = os.environ.get("DATA_ROOT", "<set DATA_ROOT to your benchmark root>")
    if not manifest.is_file():
        print("Missing", manifest, file=sys.stderr)
        return 1
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    print(f"Manifest: {manifest}")
    print(f"DATA_ROOT: {data_root}")
    print(f"Example rows: {len(rows)}")
    for r in rows[:3]:
        print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
