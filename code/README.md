# Copied evaluation code

These files are **verbatim copies** of the scripts at the repository root (`CVC26/*.py`) for publication bundling (e.g. Zenodo).

**Run with working directory = repository root** (`CVC26/`), not this folder, so relative paths such as `Test/` and `autoencoder_model.pth` resolve as in the main project.

Preferred entrypoints: `../experiments/exp_E*.py` (they `cwd` to repo root and invoke scripts here).

Metrics are written to `../csv/runs/*.csv` via [`results_io.py`](results_io.py) (`write_run_csv`).
