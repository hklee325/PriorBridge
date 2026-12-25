# Aggregate results

Run `python -m analysis.tables --output-dir outputs/tables` from the repository root. Use a dedicated output directory. Repeating the command replaces generated files. The exported CSV files preserve the display strings in the manuscript, including math delimiters, bold markup and typographic minus signs. For calculations use the numerical sources below. The 32 blocks include sub-tables with shared numbers. `S3.8.json` reconstructs the reported sign sensitivity calculation.

## Source map

| Tables | Inputs | Reconstruction |
| --- | --- | --- |
| 1 | `ivc/architectures.csv` | Architecture descriptions and registered parameter inventory. |
| 2–4, S2, S7.3–4 | `corrected_test_metrics.csv`, `ivc/run_metrics.csv` | The original 45 test records plus 10 additional test and 40 validation records. Means, sample SDs, paired differences, intervals and direction counts use seed IDs. |
| 5, S3.1, S3.3–6, S3.8 | `ivc/validation_conditions.csv`, `ivc/test_per_seed_metrics.csv`, `ivc/test_mismatch_source_overlap.csv` | Per split and model seed, A, B, C, D and five C realizations. Check C against their metric mean. Restore exact-set numerators from the known denominators. Same-source counts describe five shared assignments. |
| S1 | `ivc/split_summary.csv`, `task_a_prior_P_off.csv`, `task_a_static_adjacency.csv` | Split statistics from unique patch labels. Restore the unit diagonal for the conditional-frequency table. The static matrix adds identity and normalizes rows. |
| S3.2 | `ivc/validation_residuals.csv`, `phase2a_all_edges_5seed_summary.csv` | Recorded gate and residual summaries, active counts from rounded fractions × 3,080 and average effective adjacency. Diagonal cells are omitted in the active-count table. |
| S4 | `ivc/label_scores.csv` | Per-label F1 and AP in percent, positive support and five seeds per relation design. |
| S5 | `ivc/ece.csv` and run metrics | Two ECE definitions in fractions, transformed to percent. NLL and Brier retain native units. |
| S6 | `ivc/lsr_diagnostics.csv` and run metrics | Selected gate, matrix distances, terminal gate and peak shift over logged epochs, with same-seed LSR minus Static-only scores. Epoch numbers here are one-based. The binding file uses zero-based epochs. |
| S7.1–2 | `ivc/error_counts.csv` and run metrics | Three classifiers × five seeds × six labels. Test false positive and false negative rates use 2,893 negative and 899 positive decisions per run. Validation metrics remain separate. |
| S8 | `ivc/transitions.csv` | Test hits in common, unique to either model, or missed by both. Weight each stratum by its share of 632 patches, including the four zero-label patches. |
| S9 | `phase2b_efficiency_summary.csv` | Reformat seven measured configurations, with batch sizes 1, 16 and 64. |

The first five metrics of the independent run records and test intervention files use fractions. Validation intervention columns ending in `_pct` and label scores use percentages. Validation summaries retain archive precision. Hamming loss, NLL and Brier favor smaller values. All other primary metrics favor larger values. Confidence intervals cover training-seed variability conditional on the split. The builder uses the study's recorded aggregate measurements. Raw logits, per-patch calibration bins, model fitting and timing runs cannot be reconstructed from these CSV files alone.

## Original release records

[Run identities](run_bindings.csv) and [follow-up identities](../configs/followup_bindings.json) link the two training series to their historical file digests. Original validation summaries (`task_a_4cond_*`), gate summaries (`task_b_*`), label and Static-only comparison files (`task_c_*`, `task_d_*`, `task0_*`) and timing overheads remain available for continuity. The current Figure 4 uses the PriorBridge–LSR contrast. The older Static-only panels do not supply that comparison.

Use these derived materials under the [dataset and third-party terms](../THIRD_PARTY_NOTICES.md).
