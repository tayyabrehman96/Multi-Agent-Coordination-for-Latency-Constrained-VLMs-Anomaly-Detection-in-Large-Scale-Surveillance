# Machine-generated result CSVs

Files in this directory are **overwritten** when you run the corresponding evaluation script from the repository root (with data and weights in place). Each CSV includes `generated_utc` and `hostname` for traceability.

| CSV | Produced by |
|-----|-------------|
| `frame_results_ucf.csv` | `generate_results.py` / `exp_E1_frame_level_ucf.py` |
| `ablation_ucf.csv` | `ablation_study.py` / `exp_E2_ablation_cascade.py` |
| `latency_stages.csv` | `latency_benchmark.py` / `exp_E3_latency_profile.py` |
| `cross_dataset.csv` | `cross_dataset_evaluation.py` / `exp_E4_cross_dataset.py` |
| `scaling_streams.csv` | `multi_agent_benchmark.py` / `exp_E5_multiagent_scaling.py` |
| `ae_reconstruction_metrics.csv` | `final_metrics.py` / `exp_E6_ae_training_metrics.py` |

Implementation: [`code/results_io.py`](../../code/results_io.py) (`write_run_csv`).

See also **[`../../GUIDELINES.md`](../../GUIDELINES.md)** (how these CSVs differ from `anomaly_dashboard.py` exports and from local video manifests).

**Note:** `generate_results.py` evaluates a **subset** of frames under `Test/` unless you point it at a full benchmark layout; see the `evaluation_note` column in the CSV.
