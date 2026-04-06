# Experiments ↔ paper mapping

Run from **repository root** (parent of `CVCIMP26/`). Each `exp_E*.py` sets `cwd` and invokes [`../code/`](../code/).

| ID | LaTeX labels (template.tex) | Paper (Section 5) | Run | Generated CSV | Code |
|----|----------------------------|-------------------|-----|-----------------|------|
| E1 | `subsec:frame_results`, `tab:frame_results` | Frame-level detection (UCF path / subset) | `exp_E1_frame_level_ucf.py` | `csv/runs/frame_results_ucf.csv` | `generate_results.py` |
| E2 | `subsec:ablation_efficiency`, `tab:ablation` | Cascade ablation | `exp_E2_ablation_cascade.py` | `csv/runs/ablation_ucf.csv` | `ablation_study.py` |
| E3 | `tab:latency` | Latency profiling | `exp_E3_latency_profile.py` | `csv/runs/latency_stages.csv` | `latency_benchmark.py` |
| E4 | `subsec:cross_dataset`, `tab:cross_dataset` | Cross-dataset | `exp_E4_cross_dataset.py` | `csv/runs/cross_dataset.csv` | `cross_dataset_evaluation.py` |
| E5 | `subsec:multiagent_eval`, `tab:scaling` | Multi-agent scaling | `exp_E5_multiagent_scaling.py` | `csv/runs/scaling_streams.csv` | `multi_agent_benchmark.py` |
| E6 | `subsec:ae_scoring` | AE reconstruction + detection sample | `exp_E6_ae_training_metrics.py` | `csv/runs/ae_reconstruction_metrics.csv` | `final_metrics.py` |

**Literature baselines** (not produced by our models): [`../csv/reference/literature_ucf_frame_auc_baselines.csv`](../csv/reference/literature_ucf_frame_auc_baselines.csv).

**End-to-end help:** [`../GUIDELINES.md`](../GUIDELINES.md).

Optional: `load_manifest_example.py` reads [`../csv/manifests/ucf_crime_manifest.template.csv`](../csv/manifests/ucf_crime_manifest.template.csv).
