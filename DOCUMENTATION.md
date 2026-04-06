# Documentation — Multi-Agent Coordination for Latency-Constrained VLMs (Surveillance AD)

This file is the **central index** for technical documentation in this bundle. It is meant for readers who want a structured overview before diving into individual Markdown files and Python entrypoints.

**Public repository:** [Multi-Agent-Coordination-for-Latency-Constrained-VLMs-Anomaly-Detection-in-Large-Scale-Surveillance](https://github.com/tayyabrehman96/Multi-Agent-Coordination-for-Latency-Constrained-VLMs-Anomaly-Detection-in-Large-Scale-Surveillance)

---

## 1. Purpose of this bundle

The bundle packages **reproducible evaluation** for a cascaded surveillance anomaly-detection stack under **weak supervision**, with emphasis on:

- **Multi-agent coordination** and messaging patterns described in the paper.
- **Latency-aware** use of heavy models (VLM) behind cheaper gates (autoencoder, object detector).
- **Standard benchmarks**: UCF-Crime (primary frame-level reporting), ShanghaiTech Campus, XD-Violence (cross-dataset / visual protocol as documented).

It is **not** a replacement for official dataset hosting. It provides **loaders**, **manifest templates**, **metrics**, and **experiment launchers** that produce machine-generated CSVs suitable for tables and figures.

---

## 2. Document index

| File | Audience | Summary |
|------|----------|---------|
| [`README.md`](README.md) | All users | Landing page: install, run, scope, citation |
| [`GUIDELINES.md`](GUIDELINES.md) | Authors & operators | End-to-end flow: which script produces which CSV; dashboard FAQ |
| [`MODELS_AND_STACK.md`](MODELS_AND_STACK.md) | Method readers | Stages I–III, software stack, honesty notes on simulated vs live VLM paths |
| [`BENCHMARKS.md`](BENCHMARKS.md) | Data curators | Dataset stats, citations, official download pointers |
| Loaders in [`code/`](code/) | Implementers | `ucf_crime_loader.py`, `shanghaitech_loader.py`, `xd_violence_loader.py` |
| [`experiments/README.md`](experiments/README.md) | Reproducibility | E1–E6 ↔ paper sections and LaTeX labels |
| [`code/README.md`](code/README.md) | Maintainers | Mirrored scripts, `cwd` conventions |
| [`csv/runs/README.md`](csv/runs/README.md) | Analysts | Generated outputs policy |
| [`csv/manifests/README.md`](csv/manifests/README.md) | Data engineers | Manifest column semantics |
| [`csv/reference/README.md`](csv/reference/README.md) | Writers | Literature baseline CSV scope |
| [`GITHUB_UPLOAD_STEP_BY_STEP.md`](GITHUB_UPLOAD_STEP_BY_STEP.md) | Release manager | Git steps for the public remote |

---

## 3. Methodology overview (concise)

### 3.1 Cascaded inference

- **Stage I:** Convolutional autoencoder on **128×128** RGB inputs; **MSE** reconstruction; thresholded anomaly score.
- **Stage II:** **YOLOv8**-class detector for object-level evidence (Ultralytics stack when installed).
- **Stage III:** VLM with **text prompts**, **abstention** via similarity threshold \(\tau_c\), and **semantic stabilization** via CLIP-style embeddings and a **prototype bank** (EMA updates in the paper narrative).

### 3.2 Multi-agent layer

Agents (event-driven and cyclical) coordinate which stages execute for each unit of work (e.g. frame or clip), supporting **early exit** and **load shedding** under latency budgets. The **offline** scripts in this repo implement the **measurement** side (accuracy metrics, timing breakdowns, scaling); a full **Redis Pub/Sub** deployment is described in the paper rather than required for every CSV in this folder.

### 3.3 Metrics

Frame-level **AUROC**, **Average Precision**, and **F1** at a selected threshold are primary; ablations report contributions of stages; latency CSVs decompose or approximate **per-stage** cost (see honesty notes in [`MODELS_AND_STACK.md`](MODELS_AND_STACK.md) for Stage III).

---

## 4. Path layouts (important)

This repository supports **two** valid layouts:

1. **Standalone:** You cloned **only** this repository. The bundle root contains `code/`, `csv/`, `experiments/`, and `results_io.py`. Experiment launchers use this root as the subprocess **working directory** for relative paths such as `Test/` and `autoencoder_model.pth`.

2. **Monorepo:** This folder lives as **`CVCIMP26/`** beside a parent `results_io.py` (e.g. a larger **CVC26** project). Launchers then use the **parent** folder as **working directory** so existing `Test/` and weight paths at that level still resolve.

Import path resolution uses [`code/_eval_bootstrap.py`](code/_eval_bootstrap.py) and [`results_io.py`](results_io.py) so `write_run_csv` always targets **`csv/runs/`** inside the bundle.

---

## 5. Reproducibility checklist

1. **Python 3.10+**, virtual environment, `pip install -r requirements.txt`.
2. **GPU** (recommended) with a matching **torch** wheel for timing experiments.
3. Download benchmarks per [`BENCHMARKS.md`](BENCHMARKS.md); set `DATA_ROOT` or equivalent as required by loaders.
4. Place **autoencoder** weights (and YOLO weights if not auto-downloaded) per script expectations.
5. Run **`experiments/exp_E1_frame_level_ucf.py`** (and others) from the correct tree level (see [`README.md`](README.md)).
6. Archive **`csv/runs/*.csv`** with your paper revision; record commit hash and dependency versions.

---

## 6. Troubleshooting

| Symptom | Likely cause | What to try |
|--------|----------------|-------------|
| `FileNotFoundError` for `results_io.py` | Wrong working directory or broken tree | Run from bundle root or monorepo root as in [`README.md`](README.md); ensure `results_io.py` exists at bundle root **or** parent in monorepo |
| Empty or missing `csv/runs/` | Path resolution or permissions | Check write access; confirm `csv/manifests/` exists (bundle marker) |
| `autoencoder_model.pth` not found | Checkpoint not placed | Add weight file or edit load path in the relevant `code/*.py` |
| VLM / Stage III not running | Optional deps or simulated path | Install optional `requirements.txt` lines; read [`MODELS_AND_STACK.md`](MODELS_AND_STACK.md) |
| `exp_E*` exits immediately | Missing `code/` script | Restore files under [`code/`](code/) |

---

## 7. Publishing to GitHub

Step-by-step commands, remotes, and `.gitignore` advice: [`GITHUB_UPLOAD_STEP_BY_STEP.md`](GITHUB_UPLOAD_STEP_BY_STEP.md).

---

## 8. Ethical note

Surveillance anomaly detection has **privacy and misuse** implications. This repository is intended for **research and responsible deployment** under applicable law and institutional policy. Do not use it to violate privacy or conduct unauthorized monitoring.
