# Models and software stack (paper-aligned)

This document states what the **manuscript** describes for Stages I–III and supporting components. It also notes what the **bundled Python scripts** actually execute today (some benchmarks simulate or partially implement Stage III).

## Stage I — Reconstruction gate (autoencoder)

- **Architecture:** Convolutional autoencoder, channels 3→32→64→128, symmetric decoder, input **128×128**, **MSE** reconstruction loss on normal frames.
- **Parameters (paper order-of-magnitude):** ~115K.
- **Code:** `ConvAutoencoder` in `generate_results.py`, `ablation_study.py`, `latency_benchmark.py`, etc.

## Stage II — Object-level cue (YOLO)

- **Model:** **YOLOv8** nano (~7M parameters); **TensorRT** optional in deployment narrative.
- **Weights:** e.g. `yolov8n.pt` (Ultralytics); not redistributed as part of this documentation obligation—download per Ultralytics license.
- **Code:** `ultralytics` in `ablation_study.py`, [`anomaly_dashboard.py`](../anomaly_dashboard.py).

## Stage III — Vision–language reasoning (VLM)

- **Paper:** Pre-trained large **vision–language backbone (LLaVA-Next family)**, fine-tuned with **anomaly-centric textual prompts**; free-form text mapped to operator categories with **abstention** when similarity is below a threshold \(\tau_c\).
- **Inference stack (paper):** **PyTorch** + **Hugging Face Transformers** for VLM forward passes.
- **Semantic stabilization:** **CLIP-style text encoder** for embeddings; **cosine similarity** to a **prototype bank** updated with exponential moving average (not the same as raw VLM token logits).

### Reproducing Stage III (checklist)

- Expect a **local GPU workstation** class machine for interactive VLM runs (see `tab:env` in the paper).
- Pin **model id / revision** in your own `requirements.txt` or environment YAML when you add a VLM inference script; the bundle’s **latency** and **ablation** code paths may use **simulated** Stage III timings or simplified scoring—see honesty notes in [`GUIDELINES.md`](GUIDELINES.md).

## Orchestration and deployment (paper narrative)

- **Redis Pub/Sub** for agent messaging; **Docker** for containerization; event-driven vs cyclical agents as in Section 3–4 of the manuscript.
- The **CVCIMP26** zip focuses on **offline evaluation** and **dashboard** tooling; full broker-backed deployment is described in the paper, not fully instantiated in every script here.

## Honesty: what runs in this repository today

| Component | Typical script behavior |
|-----------|-------------------------|
| AE scoring | Fully evaluated on tensor/frame batches when weights and data exist. |
| YOLO | Loaded when `ultralytics` is installed; used in ablation and dashboard. |
| VLM + CLIP prototypes | Described in paper; **not** always loaded in benchmark `.py` files—latency tables may use **measured AE/YOLO** plus **simulated or placeholder** Stage III costs. |
| Dashboard | **AE + YOLO only** (no VLM UI path in current `anomaly_dashboard.py`). |

For the exact line of evaluation you are running, follow [`experiments/README.md`](experiments/README.md) and inspect the corresponding script under [`code/`](code/).
