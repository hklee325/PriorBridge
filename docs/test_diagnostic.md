# Frozen residual diagnostics

These commands perform inference with a previously selected PriorBridge checkpoint. Use the same selected checkpoint for both splits, with separate reference outputs for validation and test. Keep each checkpoint paired with its own evaluation directory and split. Use only data and files you are authorized to access. Store all generated files privately.

## Reproduce the design with your own runs

From the repository root, prepare the data and use the training and evaluation commands in [the README](../README.md). For each seed 43 through 47, save the selected `best.pt`. Run `python -m priorbridge.runner evaluate` separately for validation and test with `--save-predictions`. Each resulting evaluation directory must contain `metrics.json` and `predictions.npz`. The examples assume `outputs/pb43/best.pt`, `outputs/pb43-val/` and `outputs/pb43-test/`, with corresponding names for the other seeds. Select new output paths for these diagnostics.

~~~sh
python -m analysis.interventions --data-root data/classification_dataset --prepared data/prepared --run outputs/pb43/best.pt outputs/pb43-val/predictions.npz --run outputs/pb44/best.pt outputs/pb44-val/predictions.npz --run outputs/pb45/best.pt outputs/pb45-val/predictions.npz --run outputs/pb46/best.pt outputs/pb46-val/predictions.npz --run outputs/pb47/best.pt outputs/pb47-val/predictions.npz --out outputs/validation_diagnostic.json
python -m analysis.run_test_intervention --data-root data/classification_dataset --prepared data/prepared --local-run 43 outputs/pb43/best.pt outputs/pb43-test --local-run 44 outputs/pb44/best.pt outputs/pb44-test --local-run 45 outputs/pb45/best.pt outputs/pb45-test --local-run 46 outputs/pb46/best.pt outputs/pb46-test --local-run 47 outputs/pb47/best.pt outputs/pb47-test --output outputs/test_diagnostic
~~~

The default device is CUDA. For local runs, `--device cpu` is also available. Results can depend on hardware, software, training and numerical settings. Locally trained models provide an independent implementation check. Their checkpoint or prediction digests need not match the historical records.

## Replaying the archived study

The original checkpoints, per-patch predictions and test metric files remain private. Both historical modes require the reference RTX PRO 5000 Blackwell. Ensure the device is available before running them.

- For validation, replace each `--run BEST_PT VALIDATION_NPZ` with `--paper-run SEED BOUND_PT VALIDATION_NPZ`. The original checkpoint and validation prediction hashes are in [run_bindings.csv](../results/run_bindings.csv).
- For test, supply a private JSON with `class_order` matching [the protocol](../configs/protocol_a.json) and `seeds` keyed by the five strings `43` through `47`. Each entry specifies paths `checkpoint`, `metrics` and `predictions` relative to that JSON. Use the original checkpoint, flat fixed-threshold test metrics JSON and matching logits NPZ. The runner checks the checkpoint and metric hashes in the registry and the five test prediction hashes in [the launcher](../analysis/run_test_intervention.py). If present, a per-seed `prediction_sha256`, a top-level `ordered_source_sha256` and a top-level `source_csv` (columns `sample_id`, `source_image_id`) must agree with the fixed bindings.

~~~sh
python -m analysis.run_test_intervention --data-root data/classification_dataset --prepared data/prepared --bindings private/bindings.json --output private/test_diagnostic
~~~

## Conditions and interpretation

A frozen model produces a gated, zero-diagonal residual for each patch. Each condition substitutes a residual before rectification and row normalization. All contexts, feature vectors, and learned parameters for the recipient patch remain fixed.

| Condition | Residual supplied to the recipient |
| --- | --- |
| A | Its own residual |
| B | Mean of all other residuals in the same partition and model seed, accumulated in float64 and cast to float32 |
| C | The residual of a different patch assigned by a derangement |
| D | Zero, retaining the identity and the empirical prior |

For C, NumPy PCG64 generates random permutations for seeds 101, 202, 303, 404 and 505. Rejection of permutations with any fixed point yields a uniform derangement under uniform sampling. The same five assignments are reused across model seeds within each split. Distinct patches can share a source photograph. For each recipient, the conditional expectation of the assigned residual over uniform derangements equals B. C averages each metric over the five frozen realizations within a model seed. Nonlinear normalization, thresholding and metric aggregation intervene between these quantities. B minus C cannot identify a pure causal mismatch effect.

A minus C is the primary contrast. A minus B and B minus C provide complementary comparisons. Compare C with D as well, since mismatching a patch may retain useful information. These comparisons measure dependence within frozen models. Superiority over an independently trained alternative is a separate question. Validation was used to select checkpoints. The historical test split had already informed the study. Neither split provides an untouched confirmatory sample.

## Checks and outputs

Both modes use the prescribed six labels, threshold 0.5, float32 forward passes, TF32 disabled for matrix multiplication and enabled for cuDNN. Validation uses batches of 16 patches and 64 for residual reinjection. It requires the matched logits to agree within an absolute 0.0001 of the reference and direct logits on 616 patches. The JSON includes per-permutation scores, per-seed metrics and paired differences in native units, with five-seed intervals when applicable.

The test runner verifies the ordered 632 patches and 135 source photographs. Source IDs come from the filename prefix before `_crop_`. Native inference and reinjection both use batches of 16. Before B, C or D, all five models must pass A against the saved reference. Absolute tolerances are 0.0001 for logits, 0.000026 for probabilities and 0.000001 for each of the seven metrics in native units. Every fixed-threshold decision must agree.

The test output includes `per_seed_metrics.csv` (native score units), `condition_summary.csv`, `paired_contrasts.csv`, `mismatch_source_overlap.csv`, private prediction archives and a final `complete.json`. Summary and contrast tables use percentages and percentage points for the first five metrics, with NLL and Brier in native units. Reported 95% Student intervals use five paired model-seed differences, sample SD and four degrees of freedom. They describe seed variation conditional on the observed split. The five permutations do not multiply the sample size.

## Compare predictions across trained models

The separate aggregation command accepts test NPZ exports from all eleven model IDs. Supply `--run MODEL SEED TEST_NPZ` once per run. Include the same seeds for PriorBridge and each requested paired comparator. For example, after evaluating all three models for seed 43, run

~~~sh
python -m analysis.compare_predictions --prepared data/prepared --run priorbridge_v2_static_anchor_bce 43 outputs/pb43-test/predictions.npz --run unified_graph_prior_only_bce 43 outputs/static43-test/predictions.npz --run v1_lsr_bce 43 outputs/lsr43-test/predictions.npz --out outputs/test_comparison.json
~~~

The JSON includes per-label metrics, false positives and negatives, predicted cardinality and probability scores. The original `paired_counts_by_seed` and `paired_summary` fields compare PriorBridge with Static-only. The `pb_minus_lsr` block uses LSR as the comparator. Each stratum's contribution divides its net change in exact-set hits by the full test size and expresses the result in percentage points.
