# Guidelines: architecture → data → CSV → results

Use this page to choose **which build** you run and **which CSV** you get. The paper’s **full cascade** (Stages I+II+III) is not identical to every script in the repository.

## FAQ: Code, experiments, and dashboard CSV

**Where is the code?**

- **Evaluation logic** lives in the repository root (`generate_results.py`, `ablation_study.py`, …) and **mirrored copies** under [`CVCIMP26/code/`](code/) (same behavior; experiments call the copies with `cwd` = repo root).
- **One-command paper-aligned runs** are the small launchers in [`CVCIMP26/experiments/`](experiments/) — e.g. `exp_E1_frame_level_ucf.py` → runs `code/generate_results.py`. See [`experiments/README.md`](experiments/README.md) for E1–E6 ↔ LaTeX table/section labels.

**We exported a CSV from `anomaly_dashboard.py`. Do we feed that into the paper experiments (E1–E6)?**

**No — not automatically and not by default.** Those experiments read **frames / videos / benchmarks** (e.g. `Test/`, or full UCF roots passed to loaders), plus checkpoints like `autoencoder_model.pth`. They do **not** read your dashboard export as input.

| Artifact | What it is | Feeds into |
|----------|------------|------------|
| **Dashboard export CSV** | Session log: paths, event type, reconstruction error, duration, `exported_utc` | **Your** audits, plots, or any **custom** script you write — *not* `exp_E1`–`exp_E6` |
| **`CVCIMP26/csv/runs/*.csv`** | Metrics from evaluation scripts (AUROC, ablation rows, latency, …) | **Paper tables** (copy values into `template.tex` Section 5) |

**So what matches “the experiments in the paper”?**

- **E1–E6** + the scripts under `CVCIMP26/code/` (and benchmark data paths) — that pipeline produces **`csv/runs/`** outputs aligned with Section 5.
- The **dashboard** is a **separate** Stage I+II tool for browsing frames and exporting events; it supports the same *ideas* (AE gate, YOLO) but is **not** the same code path as the full paper evaluation loop.

If you need dashboard exports to drive a **follow-on** step (e.g. re-score listed paths, merge with labels), add a small Python script that reads the dashboard CSV columns — the repo does not include that bridge today.

## 1. Which build am I running?

| Build | Stages | Typical entrypoint | Output CSV role |
|-------|--------|--------------------|-----------------|
| **Paper metrics (subset / full protocol)** | I (+ II in ablation) | `CVCIMP26/experiments/exp_E*.py` | `CVCIMP26/csv/runs/*.csv` — AUROC/AP/F1, ablation, latency, cross-dataset, scaling, AE+recon sample |
| **Operator dashboard** | I + II only | [`anomaly_dashboard.py`](../anomaly_dashboard.py) | **Export CSV** (save dialog): per-event rows with reconstruction error |
| **Dataset index (local videos)** | N/A (metadata) | `build_videos_dataset_csv.py` | `CVCIMP26/csv/local_*_manifest*.csv` |

**Thresholds:** Dashboard constants `RECONSTRUCTION_THRESHOLD` and `CONFIDENCE_THRESHOLD` correspond conceptually to cascade gates (\(\tau_1\), \(\tau_2\)) in the paper; numerical values are **deployment-tunable**, not guaranteed to match a single row in `tab:latency`.

## 2. Benchmark data layout

1. Download **UCF-Crime**, **ShanghaiTech**, **XD-Violence** from official sources (see [`BENCHMARKS.md`](BENCHMARKS.md)).
2. Point loaders via CLI flags on cross-dataset / ablation scripts or set paths in your environment.
3. For quick AE demos, extracted frames under repo-relative `Test/` are used by `generate_results.py` (see script comments—this is a **subset**, not the full 290-video protocol unless you wire full data).

## 3. Generating result CSVs (research)

From the **bundle root** (this folder if the Git repo is standalone):

```text
python experiments/exp_E1_frame_level_ucf.py
```

From a **monorepo** root that contains `CVCIMP26/`:

```text
python CVCIMP26/experiments/exp_E1_frame_level_ucf.py
```

Each experiment overwrites or creates the matching file under [`csv/runs/`](csv/runs/) with `generated_utc` and `hostname`. Mapping: [`experiments/README.md`](experiments/README.md) (includes LaTeX `\label{...}` for tables/sections).

## 4. Local `videos/` manifests

```text
python build_videos_dataset_csv.py
python build_videos_dataset_csv.py --per-frame CVCIMP26/csv/local_frames_dataset_manifest.csv --frame-stride 5 --max-frames-per-video 2000
```

See [`../videos/README.md`](../videos/README.md). These CSVs support **custom clips** and weak filename-based labels—not a replacement for UCF temporal ground truth.

## 5. Dashboard export CSV (operator / audit)

1. Run `python anomaly_dashboard.py` (configure `IMAGE_DIR`, model paths at top of file).
2. Use **Export CSV** in the GUI. Columns: `path`, `type`, `reconstruction_error`, `duration_frames`, **`exported_utc`** (ISO timestamp for the export batch).
3. Use **dated filenames** (e.g. `dashboard_events_2026-04-06.csv`) for human traceability alongside `exported_utc`.

This file is **not** the same as `csv/runs/frame_results_ucf.csv` and does **not** by itself populate LaTeX tables in Section 5.

## 6. Literature baselines (not our runs)

Third-party AUC/latency summaries: [`csv/reference/literature_ucf_frame_auc_baselines.csv`](csv/reference/literature_ucf_frame_auc_baselines.csv) (`value_kind=literature_reported`).

## Flow overview

```mermaid
flowchart TB
  subgraph data [Data]
    V[videos_folder]
    T[Test_or_full_benchmark]
  end
  subgraph builds [Build]
    E[exp_E_star_scripts]
    D[anomaly_dashboard]
    M[build_videos_dataset_csv]
  end
  subgraph out [CSV]
    R[csv_runs]
    DC[dashboard_export]
    LM[local_manifests]
  end
  V --> M
  T --> E
  T --> D
  M --> LM
  E --> R
  D --> DC
```
