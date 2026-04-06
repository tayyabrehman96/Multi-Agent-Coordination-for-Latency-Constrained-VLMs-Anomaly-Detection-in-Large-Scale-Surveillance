# Multi-Agent Coordination for Latency-Constrained VLMs (legacy monorepo README)

> **Prefer [`README.md`](README.md)** for the public GitHub landing page when this folder is the **repository root**.  
> The text below describes the older layout where **`CVCIMP26/`** sits inside a larger monorepo (e.g. parent `CVC26`).

---

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official research code companion for **multi-agent coordination**, **cascade early-exit**, and **latency-aware use of vision–language models (VLMs)** in large-scale surveillance anomaly detection.

**Repository:** [github.com/tayyabrehman96/Multi-Agent-Coordination-for-Latency-Constrained-VLMs-Anomaly-Detection-in-Large-Scale-Surveillance](https://github.com/tayyabrehman96/Multi-Agent-Coordination-for-Latency-Constrained-VLMs-Anomaly-Detection-in-Large-Scale-Surveillance)

---

## Abstract (repository scope)

This codebase implements a **three-stage cascaded pipeline**: (1) convolutional autoencoder reconstruction gating, (2) YOLOv8 object-level screening, (3) selective **VLM** reasoning with semantic stabilization (CLIP-style text embeddings and prototype matching). **Event-driven** and **cyclical** agents coordinate over a **publish–subscribe** style architecture described in the paper. Evaluation covers **UCF-Crime**, **ShanghaiTech Campus**, and **XD-Violence** under weak supervision, with reporting of frame-level **AUROC / AP / F1**, ablations, **per-stage latency**, cross-dataset behavior, and **multi-stream scaling**.

The **`CVCIMP26/`** directory is the **curated evaluation bundle**: manifest templates, experiment launchers (`exp_E1`–`exp_E6`), mirrored evaluation scripts, and machine-generated CSV outputs under `CVCIMP26/csv/runs/`.

---

## What this repository includes

| Area | Description |
|------|-------------|
| **Cascade evaluation** | Frame-level scoring, ablation, latency, cross-dataset, scaling (`CVCIMP26/experiments/`, `CVCIMP26/code/`) |
| **Benchmark manifests** | CSV templates for UCF-Crime, ShanghaiTech, XD-Violence (`CVCIMP26/csv/manifests/`) |
| **Results workflow** | Scripts write metrics to `CVCIMP26/csv/runs/` with timestamps and hostname (see `results_io.py`) |
| **Literature baselines** | Third-party AUC references only — `CVCIMP26/csv/reference/literature_ucf_frame_auc_baselines.csv` |
| **Documentation** | `CVCIMP26/BENCHMARKS.md`, `MODELS_AND_STACK.md`, `GUIDELINES.md` |

---

## What is not redistributed here

- Full **UCF-Crime / ShanghaiTech / XD-Violence** video archives (download from official sources; see `CVCIMP26/BENCHMARKS.md`).
- **Pretrained weights** by default (e.g. `autoencoder_model.pth`, `yolov8n.pt`) — obtain or train per `GUIDELINES.md` and `.gitignore` policy.
- Raw **paper PDF** — cite the camera-ready publication when available.

---

## Repository layout (high level)

```text
.
├── CVCIMP26/                    # Evaluation bundle & docs (start here)
│   ├── BENCHMARKS.md
│   ├── MODELS_AND_STACK.md
│   ├── GUIDELINES.md
│   ├── benchmarks/video/
│   ├── code/                    # Evaluation script copies
│   ├── csv/
│   │   ├── manifests/           # Benchmark index templates
│   │   ├── runs/                # Generated metrics (local; may be gitignored)
│   │   └── reference/           # Literature-only CSV
│   ├── experiments/           # exp_E1 … exp_E6 launchers
│   └── requirements.txt
├── results_io.py               # CSV writer used by evaluation scripts
├── generate_results.py         # Root-level eval (also under CVCIMP26/code/)
├── anomaly_dashboard.py        # Optional AE+YOLO GUI (Stage I+II)
├── template.tex                # Manuscript source (if included)
├── sample.bib
└── videos/                     # Optional local demo clips (your data)
```

**Important:** Experiment launchers assume the **repository root** is the working directory (parent of `CVCIMP26/`). Clone the **full tree**, not only the `CVCIMP26` subfolder, unless you refactor paths.

---

## Installation

### 1. Clone

```bash
git clone https://github.com/tayyabrehman96/Multi-Agent-Coordination-for-Latency-Constrained-VLMs-Anomaly-Detection-in-Large-Scale-Surveillance.git
cd Multi-Agent-Coordination-for-Latency-Constrained-VLMs-Anomaly-Detection-in-Large-Scale-Surveillance
```

### 2. Virtual environment

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate
```

### 3. Dependencies

```bash
pip install --upgrade pip
pip install -r CVCIMP26/requirements.txt
```

For **GPU**, install a CUDA-enabled `torch`/`torchvision` build from [pytorch.org](https://pytorch.org/get-started/locally/) before or after the line above.

### 4. Optional: VLM stack

When you run or extend **Stage III** inference with Hugging Face, uncomment and install the optional lines at the bottom of `CVCIMP26/requirements.txt` (`transformers`, etc.).

---

## Data and checkpoints

1. Download benchmarks per **`CVCIMP26/BENCHMARKS.md`**.
2. Place extracted **test frames** or configure dataset roots for loaders (`ucf_crime_loader.py`, etc.).
3. Add **`autoencoder_model.pth`** (and `yolov8n.pt` if missing) at the **repository root** as expected by scripts, or adjust paths in CLI / config.

Local clip manifests: run `python build_videos_dataset_csv.py` from the repo root (see `videos/README.md`).

---

## Running experiments (paper-aligned)

From the **repository root**:

```bash
python CVCIMP26/experiments/exp_E1_frame_level_ucf.py
```

| ID | Output CSV (under `CVCIMP26/csv/runs/`) |
|----|----------------------------------------|
| E1 | `frame_results_ucf.csv` |
| E2 | `ablation_ucf.csv` |
| E3 | `latency_stages.csv` |
| E4 | `cross_dataset.csv` |
| E5 | `scaling_streams.csv` |
| E6 | `ae_reconstruction_metrics.csv` |

Full mapping to LaTeX labels: **`CVCIMP26/experiments/README.md`**.

---

## Documentation index

| Document | Purpose |
|----------|---------|
| [CVCIMP26/GUIDELINES.md](CVCIMP26/GUIDELINES.md) | Architecture → data → CSV; dashboard vs experiments FAQ |
| [CVCIMP26/MODELS_AND_STACK.md](CVCIMP26/MODELS_AND_STACK.md) | AE, YOLOv8, LLaVA-Next, CLIP-style head, honesty on simulated stages |
| [CVCIMP26/BENCHMARKS.md](CVCIMP26/BENCHMARKS.md) | Dataset stats and official links |

---

## Citation

If you use this code, cite **our paper** (use your camera-ready BibTeX when published) and the **original datasets** (e.g. Sultani et al. for UCF-Crime). Bibliography keys are exemplified in `sample.bib`.

---

## License

This project is released under the **MIT License** — see the [`LICENSE`](LICENSE) file in the repository root (add one if missing).

---

## Contact

**Tayyab Rehman** — [github.com/tayyabrehman96](https://github.com/tayyabrehman96)

For issues and reproducibility questions, please open a **GitHub Issue** in this repository.

---

## Acknowledgments

Benchmark creators and the open-source PyTorch, Ultralytics, and Hugging Face communities.
