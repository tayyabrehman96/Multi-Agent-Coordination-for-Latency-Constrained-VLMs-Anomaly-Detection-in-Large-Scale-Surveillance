# Video anomaly benchmarks (index)

This folder is the **documentation index** for surveillance **video** benchmarks used in the paper. Raw videos and extracted features are **not** stored here.

## Read next

- **[`../../BENCHMARKS.md`](../../BENCHMARKS.md)** — statistics table, official links, loader references (aligned with `template.tex` §5 `\label{subsec:dataset}`).
- **[`../../csv/manifests/README.md`](../../csv/manifests/README.md)** — column schema for manifest templates.
- **[`../../GUIDELINES.md`](../../GUIDELINES.md)** — how to go from data → experiments → `csv/runs/`.

## Manifest templates (copy to your machine after download)

| Benchmark | Template |
|-----------|----------|
| UCF-Crime | [`../../csv/manifests/ucf_crime_manifest.template.csv`](../../csv/manifests/ucf_crime_manifest.template.csv) |
| ShanghaiTech Campus | [`../../csv/manifests/shanghaitech_manifest.template.csv`](../../csv/manifests/shanghaitech_manifest.template.csv) |
| XD-Violence | [`../../csv/manifests/xd_violence_manifest.template.csv`](../../csv/manifests/xd_violence_manifest.template.csv) |

## Local clips

For repository-local `videos/`, manifests are generated under `CVCIMP26/csv/` via `build_videos_dataset_csv.py` (see [`../../../videos/README.md`](../../../videos/README.md)).
