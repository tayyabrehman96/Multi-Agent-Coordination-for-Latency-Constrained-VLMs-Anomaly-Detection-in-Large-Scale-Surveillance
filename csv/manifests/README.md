# Benchmark manifest templates

CSV templates list **columns and example rows** only. After you download each benchmark, replace paths with entries under your `DATA_ROOT`.

## Files

| File | Benchmark |
|------|-----------|
| [`ucf_crime_manifest.template.csv`](ucf_crime_manifest.template.csv) | UCF-Crime |
| [`shanghaitech_manifest.template.csv`](shanghaitech_manifest.template.csv) | ShanghaiTech Campus |
| [`xd_violence_manifest.template.csv`](xd_violence_manifest.template.csv) | XD-Violence |

## Schema (all templates)

`row_id`, `dataset_key`, `split`, `video_id`, `relative_path`, `category`, `ground_truth_binary`, `annotation_source`, `notes`

## Try loading

From repository root:

```bash
python CVCIMP26/experiments/load_manifest_example.py
```

Set `DATA_ROOT` in the environment to your local benchmark root when you integrate these into training/eval code.
