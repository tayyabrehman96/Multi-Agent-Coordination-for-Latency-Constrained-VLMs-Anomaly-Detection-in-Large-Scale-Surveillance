# Reference tables (literature only)

Files here summarize **published** numbers from cited work. They are **not** outputs of our trained models.

## `literature_ucf_frame_auc_baselines.csv`

| Column | Meaning |
|--------|---------|
| `method` | Method name |
| `auc_pct` | Reported frame-level AUC (UCF-Crime context) |
| `latency_note` | Qualitative latency as stated in comparisons |
| `value_kind` | Always `literature_reported` for these rows |
| `source` | Short citation / venue hint |

Use this for Related Work / SOTA discussion; compare against your own runs in `../runs/` after executing `experiments/exp_E*.py`.
