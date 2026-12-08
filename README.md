# PriorBridge

**Prior-Anchored Residual Relation Reasoning for Multi-Label Bridge Defect Classification**

Accompanying manuscript prepared for submission to *Automation in Construction*.

PriorBridge estimates a directed conditional label-relation matrix from unique training patches. A multi-scale ResNet-50 encoder supplies a visual representation for an image-dependent, zero-diagonal correction. A bounded scalar gate starts at zero. Rectification and row normalization give the effective relation used by the label-node classifier.

On the CODEBRIM Protocol A test split, the five-seed mean subset accuracy was **66.55%** (sample SD **1.58 percentage points**) and mAP was **87.21%** (SD **0.72 percentage points**). Relative to Static-only, PriorBridge gained 0.51 percentage points in subset accuracy. Static-only retained higher mAP/F1 and lower negative log-likelihood and Brier score. Per-model, per-seed results at the primary threshold are in [corrected_test_metrics.csv](results/corrected_test_metrics.csv).

## Installation

Run the commands from the repository root using Python 3.12 in an isolated environment. For the reference CUDA build, install the matching PyTorch wheels first. For a CPU smoke test, use the CPU build of the same PyTorch and torchvision releases. Obtain the dataset from its depositors. The paper checkpoints are held separately.

```shell
python -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu132
python -m pip install -r requirements.txt
python -m pytest -q
```

The conda environment definition is an alternative starting point. See the [recorded and tested environments](docs/Environment.md).

## Dataset preparation

Obtain the **ordinary classification archive** and **balanced classification archive** from the CODEBRIM v1.0 deposit. Extract the ordinary archive under `data/` so that `data/classification_dataset/` contains `metadata/`, `train/`, `val/` and `test/`. Keep the balanced archive as a ZIP. Run preparation once with a new output directory. Review the [original agreement](https://zenodo.org/records/2620293/files/license.md?download=1) and [official download record](https://zenodo.org/records/2620293).

```shell
python -m priorbridge.prepare --data-root data/classification_dataset --balanced-zip data/CODEBRIM_classification_balanced_dataset.zip --output data/prepared
```

The official training multiset contains 9,209 occurrences of 6,481 unique training patches. The empirical prior counts each unique patch once. Validation uses 616 patches and the test partition uses 632. Label order is Crack, Spallation, Efflorescence, ExposedBars, Corrosion and Background.

## Training

Each study run uses one of the nine registry IDs and a seed from 43 through 47. The example launches one complete PriorBridge run on CUDA with locally prepared data. Point `--data-root` and `--prepared` to your own directories. Training and evaluation both accept `--config PATH`, which defaults to `configs/protocol_a.json`. For comparisons with the paper checkpoints, use the original settings and label order. The paper used random initialization, 150 epochs, batch size 16 and batch-level cosine restarts. The best checkpoint is selected by fixed-0.5 validation subset accuracy, with ties going to the earlier epoch. [Protocol and full model list](docs/Training.md)

```shell
python -m priorbridge.runner train --config configs/protocol_a.json --model priorbridge_v2_static_anchor_bce --seed 43 --data-root data/classification_dataset --prepared data/prepared --output outputs/pb43
```

## Evaluation

Use the selected checkpoint and a new output directory for each partition. Fixed 0.5 is the primary reporting threshold. The evaluation transform resizes the shorter side to 224, center-crops to 224 and converts RGB to a tensor. It applies no ImageNet normalization. The optional saved predictions are private inputs to subsequent analyses.

```shell
python -m priorbridge.runner evaluate --config configs/protocol_a.json --data-root data/classification_dataset --prepared data/prepared --checkpoint outputs/pb43/best.pt --split validation --device cuda --output outputs/pb43-val --save-predictions
python -m priorbridge.runner evaluate --config configs/protocol_a.json --data-root data/classification_dataset --prepared data/prepared --checkpoint outputs/pb43/best.pt --split test --device cuda --output outputs/pb43-test --save-predictions
```

## Relation-design variants

| Comparison | Experimental identity |
| --- | --- |
| ResNet-50+BCE, ResNet-50+ASL | Shared single-scale backbone with binary cross-entropy or asymmetric loss |
| MSF+BCE | Multi-scale visual fusion and a linear classifier |
| ML-GCN-style+BCE, ML-Decoder+BCE | Protocol-adapted comparison heads on the shared backbone |
| Identity, Static-only, Dynamic-only | Unified label-node head with identity, fixed empirical relation, or learned relation |
| PriorBridge | Fixed empirical anchor with a gated image-conditioned residual |

See [protocol settings](configs/protocol_a.json) for registry IDs and graph parameters. [Run bindings](results/run_bindings.csv) associate each model/seed with digests of its historical configuration, selected weights and evaluation records. These digests identify the original private assets.

## Mechanism analysis

The analysis tools cover prior construction, learned gates and effective edges, validation-only residual interventions, per-label performance, cardinality strata and paired changes in exact-match predictions. Figure 3 and Figure 4 can be regenerated directly from included aggregate statistics. No private data, checkpoints or GPU are required for these two commands.

```shell
python -m analysis.figure3 --out outputs/figures
python -m analysis.figure4 --out outputs/figures
```

The [analysis guide](docs/Analysis.md) describes the four inference conditions, input formats and commands for locally generated predictions.

## Computational efficiency

The recorded comparison uses synthetic 224×224 RGB inputs, strict FP32, CUDA-event timings and separate PyTorch FLOP and fvcore MAC counts. The [efficiency summary](results/phase2b_efficiency_summary.csv) contains the recorded measurements. To run the same protocol on the reference GPU using a local prior:

```shell
python -m analysis.efficiency --prepared data/prepared --out outputs/efficiency.json
```

## Reproducibility notes

We evaluated the 45 selected checkpoints (nine models, seeds 43–47) on the 616 original validation patches using this package's model, preprocessing and evaluation code. On the reference RTX PRO 5000 Blackwell, the raw logits, all decisions at threshold 0.5 and all seven reported validation metrics matched the saved results for every run. The largest absolute probability difference was 2.98 × 10⁻⁸ (rounded). The stored probabilities use float32 and the evaluation routine computes probabilities in float64. For PriorBridge, the five learned gates and all per-image effective relation matrices also matched the original validation outputs.

This implementation follows the documented study protocol. The complete training source tree for every historical run has not been recovered. Independent retraining of the 45 models remains unverified. The dataset, weights and per-image predictions are excluded from this repository.

## Citation

The accompanying manuscript is *PriorBridge: Prior-Anchored Residual Relation Reasoning for Multi-Label Bridge Defect Classification*. The software citation metadata is in [CITATION.cff](CITATION.cff). Also cite Mundt et al., CVPR 2019, when using CODEBRIM. [Dataset and paper](https://zenodo.org/records/2620293)

## License

Original PriorBridge source code is licensed under the [MIT License](LICENSE), copyright © 2026 Haikun Li. Third-party code retains its upstream licenses and copyright notices. The MIT grant for original code does not extend to CODEBRIM or the data-derived research results. See the [third-party notices and dataset terms](THIRD_PARTY_NOTICES.md).
