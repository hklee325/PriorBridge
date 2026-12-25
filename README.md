# PriorBridge

Research software for *Revisiting Static and Image-Conditioned Label Relations for Multi-Label Bridge Defect Classification*. This package accompanies a manuscript in preparation. It covers 11 configurations on CODEBRIM, with five seeds per configuration.

The study distinguishes a **within-model diagnostic** from an **independent training comparison**. For five fixed PriorBridge models, replacing the matched residual with a mismatched one reduced test exact-set accuracy by 1.272 percentage points on average (A minus C). Across separately trained models, PriorBridge minus LSR averaged +0.190 points (95% paired t interval −1.801 to +2.181). The latter comparison fell short of our practical advantage criterion. Equivalence remains unestablished. LSR had the more favorable test mean on each of the six other metrics. The intervals describe variation across seeds on a fixed split.

## Start with the reported results

Run from the repository root using Python 3.12. The table builder uses the standard library alone.

```sh
python -m analysis.tables --output-dir outputs/tables
```

This writes five main tables and 27 supplementary table blocks as CSV plus a Markdown compilation and the reported S3.8 sensitivity calculation. The [results guide](results/README.md) identifies the aggregate inputs, units and limits of reconstruction. No images, checkpoints, network access or GPU are needed for this step.

## Installation

Use a dedicated environment. For GPU work, first install the appropriate PyTorch 2.12.1 and torchvision 0.27.1 builds for your system. See [environment notes](docs/Environment.md) for the reference versions and tested platform.

```sh
python -m pip install -r requirements.txt
python -m pytest -q tests
```

Generate the two quantitative figures from aggregate results.

```sh
python -m analysis.figure3 --out outputs/figures
python -m analysis.figure4 --out outputs/figures
```

See [figure instructions](docs/Figures.md) for fonts and rendering. The editable [Figure 1 template](artwork/Figure1_template.drawio) retains the illustrative scoring example and omits the dataset photograph. [Figure 2](artwork/Figure2.drawio) is the editable method schematic.

## Dataset preparation

To run your own models, obtain the ordinary and balanced classification archives from [CODEBRIM v1.0](https://zenodo.org/records/2620293) under its [dataset agreement](https://zenodo.org/records/2620293/files/license.md?download=1). Extract the ordinary archive so that `data/classification_dataset/` contains `metadata/`, `train/`, `val/` and `test/`. Keep the balanced ZIP intact. The locations below are examples.

```sh
python -m priorbridge.prepare --data-root data/classification_dataset --balanced-zip data/CODEBRIM_classification_balanced_dataset.zip --output data/prepared
```

The training multiset has 9,209 occurrences of 6,481 distinct patches. Each unique training patch contributes once to the empirical prior. The validation and test sets contain 616 and 632 patches. Label order is Crack, Spallation, Efflorescence, ExposedBars, Corrosion, Background. Keep all prepared data and run artifacts private.

## Training

The following commands each start a full 150-epoch run. Use a separate output directory for each model and seed. Repeat for seeds 43 through 47 to follow the study design. See [training details](docs/Training.md) for sampling, learning rates, loss reductions, initialization and selection.

```sh
python -m priorbridge.runner train --model priorbridge_v2_static_anchor_bce --seed 43 --data-root data/classification_dataset --prepared data/prepared --output outputs/pb43
python -m priorbridge.runner train --model v1_lsr_bce --seed 43 --data-root data/classification_dataset --prepared data/prepared --output outputs/lsr43
python -m priorbridge.runner train --model resnet50_asl_mean --seed 43 --data-root data/classification_dataset --prepared data/prepared --output outputs/aslmean43
```

## Evaluation

Use the earliest checkpoint attaining the maximum validation exact-set accuracy at 0.5. Freeze selection before evaluating the test set. Restrict loading to trusted model files. Use fresh output directories and retain each prediction archive with its metrics.

```sh
python -m priorbridge.runner evaluate --data-root data/classification_dataset --prepared data/prepared --checkpoint outputs/pb43/best.pt --split validation --device cuda --output outputs/pb43-val --save-predictions
python -m priorbridge.runner evaluate --data-root data/classification_dataset --prepared data/prepared --checkpoint outputs/pb43/best.pt --split test --device cuda --output outputs/pb43-test --save-predictions
```

The seven primary measures are exact-set accuracy, classification mAP, micro-F1, macro-F1, Hamming loss, negative log-likelihood and Brier score. Binary decisions use a shared fixed threshold of 0.5.

## Relation-design variants

| Model | Command-line model ID | Relation or comparison |
| --- | --- | --- |
| Identity | `unified_graph_identity_bce` | Self-loops |
| Static-only | `unified_graph_prior_only_bce` | Fixed training prior |
| LSR | `v1_lsr_bce` | Prior and a gated, image-independent residual |
| Dynamic-only | `unified_graph_dynamic_only_bce` | Ungated image-conditioned correction |
| PriorBridge | `priorbridge_v2_static_anchor_bce` | Prior and a gated image-conditioned correction |
| ResNet50+BCE | `resnet50_bce` | Single-scale classifier |
| ResNet50+ASL (sum) | `resnet50_asl` | Sum over labels, averaged over examples |
| ResNet50+ASL (mean) | `resnet50_asl_mean` | Same expression averaged over examples and labels |
| MSF+BCE | `msf_bce` | Multi-scale fusion |
| ML-GCN-style+BCE | `mlgcn_resnet50_bce` | Protocol-adapted graph classifier |
| ML-Decoder+BCE | `ml_decoder_resnet50_bce` | Protocol-adapted decoder |

The two adapted heads use study-specific inputs and protocols. Their results do not estimate performance under the original authors' full training recipes.

## Mechanism analysis

```sh
python -m analysis.check_static_family
python -m analysis.prior --prepared data/prepared --out outputs/prior
```

The first command uses synthetic tensors to check the static construction and its derivatives. The second requires locally prepared data. [Frozen diagnostics](docs/test_diagnostic.md) gives the full validation and test commands for A (matched), B (leave-one-out mean), C (five fixed derangements) and D (zero), plus comparisons of private predictions. [Analysis notes](docs/Analysis.md) explain the limits of interpretation.

## Computational efficiency

Table S9 uses [archived measurements](results/phase2b_efficiency_summary.csv) for seven configurations. A separate CUDA benchmark can be run with locally prepared inputs.

```sh
python -m analysis.efficiency --prepared data/prepared --out outputs/efficiency.json
```

## Reproducibility notes

- [v1.0.0](https://github.com/hklee325/PriorBridge/releases/tag/v1.0.0) covers the original nine configurations. Historical validation forward checks covered 45 selected checkpoints. Full training-time source snapshots were unavailable. This package extends the implementation with two controls, test interventions and the current figure and table pipeline.
- [Original run identities](results/run_bindings.csv) and [follow-up identities](configs/followup_bindings.json) identify private artifacts by digest. They do not supply weights. Package tests cover synthetic inputs and aggregate arithmetic. No new full training or private-checkpoint verification is implied.
- Identical seed numbers do not establish identical augmentation streams. The study reused the CODEBRIM test split for follow-up analyses. Interpret the findings within this dataset and protocol.

## Citation

Use [CITATION.cff](CITATION.cff) for the software. When using CODEBRIM, cite the [dataset](https://doi.org/10.5281/zenodo.2620293) and Mundt et al. (CVPR 2019), as detailed in the [notices](THIRD_PARTY_NOTICES.md).

## License

The [MIT License](LICENSE) covers original PriorBridge code, copyright © 2026 Haikun Li. Third-party portions retain their notices. Dataset-derived materials, aggregate results and artwork are outside the project code license. Read [third-party and dataset terms](THIRD_PARTY_NOTICES.md) before use.
