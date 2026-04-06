"""Resolve working directory for evaluation subprocesses and ``code/`` path."""
from pathlib import Path


def bundle_root() -> Path:
    """``CVCIMP26`` bundle directory (contains ``code/``, ``csv/``)."""
    # .../CVCIMP26/experiments/_paths.py -> parents[1] == CVCIMP26
    return Path(__file__).resolve().parents[1]


def repo_root() -> Path:
    """Directory used as ``cwd`` when running ``code/*.py`` (holds ``Test/``, ``*.pth`` when applicable)."""
    b = bundle_root()
    parent = b.parent
    if (parent / "results_io.py").is_file():
        try:
            if (parent / "CVCIMP26").resolve() == b.resolve():
                return parent
        except OSError:
            pass
    return b


def code_dir() -> Path:
    return bundle_root() / "code"
