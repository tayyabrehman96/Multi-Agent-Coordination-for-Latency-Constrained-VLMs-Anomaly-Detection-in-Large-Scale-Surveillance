# Video anomaly benchmarks (official sources)

This file mirrors the **dataset statistics and roles** described in the manuscript (`template.tex`, Section 5, `\label{subsec:dataset}`, Table `\label{tab:datasets}`). It does **not** host raw videos or features.

## Summary (paper Table: datasets)

| Property | UCF-Crime | ShanghaiTech Campus | XD-Violence |
|----------|-----------|---------------------|-------------|
| Total videos | 1,900 | 437 | 4,754 |
| Duration (approx.) | ~128 h | ~12 h | ~217 h |
| Resolution | 1280×720 | 856×480 | Mixed |
| Train / Test | 1,610 / 290 | 330 / 107 | 3,954 / 800 |
| Anomaly classes | 13 | 11 | 6 |
| Annotations | Frame-level (test) | Pixel-level (test) | Temporal segments |
| Our use | Primary frame-level eval, ablation, latency, SOTA row | Cross-dataset | Cross-dataset (visual only) |

## UCF-Crime

- **Reference:** Sultani et al., CVPR 2018 — [project page](https://www.crcv.ucf.edu/projects/real-world/)
- **Protocol (paper):** 290 test videos, frame-level temporal annotations (start–end indices); weak supervision / class imbalance → AUROC, AP, F1 at optimal threshold.
- **Loader:** [`code/ucf_crime_loader.py`](code/ucf_crime_loader.py)
- **Manifest template:** [`csv/manifests/ucf_crime_manifest.template.csv`](csv/manifests/ucf_crime_manifest.template.csv)

## ShanghaiTech Campus

- **Reference:** Liu et al., CVPR 2018 — Future frame prediction / campus anomaly (see `sample.bib`: `liu2018future`).
- **Loader:** [`code/shanghaitech_loader.py`](code/shanghaitech_loader.py)
- **Manifest template:** [`csv/manifests/shanghaitech_manifest.template.csv`](csv/manifests/shanghaitech_manifest.template.csv)

## XD-Violence

- **Reference:** Wu et al., ECCV 2020 — *Not Only Look, But Also Listen* (`sample.bib`: `wu2020xdviolence`). We use **visual modality only** for consistency with the cascade.
- **Loader:** [`code/xd_violence_loader.py`](code/xd_violence_loader.py)
- **Manifest template:** [`csv/manifests/xd_violence_manifest.template.csv`](csv/manifests/xd_violence_manifest.template.csv)

## Redistribution

Do **not** commit full benchmark videos into this repository unless your license allows it. Download from official sources and set `DATA_ROOT` (or equivalent paths) as in [`GUIDELINES.md`](GUIDELINES.md).

## Local demo clips

For internal clips under `videos/`, see [`../videos/README.md`](../videos/README.md) and run `build_videos_dataset_csv.py` from the repository root to regenerate manifests under `csv/local_*_manifest*.csv`.
