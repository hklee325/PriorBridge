# Aggregate results and file identities

Use the `model` and `seed` columns to pair runs. Percentages and proportions are labeled separately.

| File or family | Population and units |
| --- | --- |
| `corrected_test_metrics.csv` | Nine model identities × five seeds. One row per model and seed, 632 test patches per row. Subset accuracy, classification mAP, F1, Hamming loss and Brier are on a 0–1 scale. NLL uses natural logarithms. Take the arithmetic mean and sample standard deviation across the five seeds for the paper comparison. |
| `run_bindings.csv` | File-level SHA-256 digests of the original source configuration, its resolved configuration, selected checkpoint, validation metrics, global threshold artifact, corrected test metrics and validation prediction archive. The digest columns identify private historical files. The portable JSON configuration uses a different on-disk representation. |
| `task_a_prior_P_off.csv`, `task_a_static_adjacency.csv` | Six-by-six empirical off-diagonal conditional prior and its row-normalized static adjacency. Computed from the 6,481 unique training patches. Row labels denote the conditioning label. |
| `task_b_gate_summary.csv`, `phase2a_all_edges_5seed_summary.csv` | Bounded best-validation gates by run, and edgewise summaries over the 616 validation patches and five seeds. |
| `task_a_4cond_*.csv` | Validation-only frozen-model interventions. Retain the headings for metric units. Paired contrasts use matched training seeds. |
| `task_c_*.csv`, `task_d_*.csv`, `task0_*.csv` | Corrected test results for Figure 4. F1 is reported in percent. Transition counts and cardinality contributions refer to paired Static-only and PriorBridge runs. A percentage-point contribution uses all 632 test patches as its denominator. |
| `phase2b_*.csv` | Recorded model-only complexity and timing measurements by architecture and batch size, with separate parameter counts, operation counters and latency/throughput units. |

These tables contain aggregate research results and identity digests. Dataset images, row-level annotations, per-patch lists and prediction tensors must be obtained or generated separately. The dataset and terms for derivatives are described in the [third-party notices](../THIRD_PARTY_NOTICES.md).
