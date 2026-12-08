# Data, training and evaluation

## Local inputs

Use the [CODEBRIM v1.0 record](https://zenodo.org/records/2620293) to obtain both the ordinary classification archive and the balanced classification archive, subject to the [dataset license](https://zenodo.org/records/2620293/files/license.md?download=1). Extract the ordinary archive locally. Keep the balanced ZIP intact. From the repository root the following examples assume the ordinary data are under `data/classification_dataset/` (with `metadata/`, `train/`, `val/`, and `test/`) and the balanced ZIP under `data/`. All paths are command-line options.

```sh
python -m priorbridge.prepare --data-root data/classification_dataset --balanced-zip data/CODEBRIM_classification_balanced_dataset.zip --output private/prepared
```

Preparation reads each ordinary image's bytes, finds labels by its basename in the official metadata XML, and preserves its physical split. The original archive contains five XML-only annotations with no ordinary image. The complete image/label/split inventory is checked against its bound digest. The class order is Crack, Spallation, Efflorescence, ExposedBars, Corrosion, Background. The XML tag CorrosionStain maps to Corrosion. The official real images, labels, sample lists, derived per-image files, and weights stay local.

Each unique patch has a canonical ID formed from the original split and ordinary relative path. The balanced archive's training members are mapped to ordinary patches by SHA-256. The helper accounts for the released archive's wrapped ZIP64 local-header offsets, validates its full digest, and reads members without extracting them. The resulting inventory has 6,481 unique training, 616 validation and 632 test patches. Each epoch uses the same balanced multiset of 9,209 training occurrences in a seed- and epoch-specific order. Validation and test use each patch once in canonical ID order.

The prior is computed once from the 6,481 unique training rows before replication. For binary label matrix Y, its entry (i,j) is the co-occurrence count divided by the support of label i. A label with zero support has a zero row. Values are stored at the original twelve decimal places before conversion to float32. The relation head removes the diagonal, applies the selected operator, restores the self-loop exactly once and normalizes the rows as defined by that operator.

## Paper configuration

`configs/protocol_a.json` contains the settings common to the 45 selected model/seed combinations. `results/run_bindings.csv` records their historical identities. Seeds 43–47 apply to each of these nine IDs.

| Comparison | Registry ID |
| --- | --- |
| ResNet-50+BCE | `resnet50_bce` |
| ResNet-50+ASL | `resnet50_asl` |
| MSF+BCE | `msf_bce` |
| ML-GCN-style+BCE (controlled implementation with one-hot label inputs) | `mlgcn_resnet50_bce` |
| ML-Decoder+BCE (standard-head adaptation) | `ml_decoder_resnet50_bce` |
| Identity | `unified_graph_identity_bce` |
| Static-only | `unified_graph_prior_only_bce` |
| Dynamic-only | `unified_graph_dynamic_only_bce` |
| PriorBridge | `priorbridge_v2_static_anchor_bce` |

The protocol uses randomly initialized ResNet-50 features, RGB with a shorter-side resize to 224, a 224 × 224 crop and tensor conversion. Training uses random crops and horizontal flips with probability 0.5. Evaluation uses a center crop. ImageNet normalization is disabled. All nine identities use these transforms, including both protocol-adapted baselines.

## Training

```sh
python -m priorbridge.runner train --model priorbridge_v2_static_anchor_bce --seed 43 --data-root data/classification_dataset --prepared private/prepared --output runs/priorbridge-s43
```

The command starts one full 150-epoch CUDA experiment and requires a new output directory. To run any other bound condition, choose its registry ID and seed. Batch size is 16, with four workers. The from-scratch SGD optimizer uses momentum 0.9, zero weight decay, and no Nesterov acceleration. The batch-wise cosine schedule has learning rates from 0.01 to 0.00001 and cycle lengths 10/20/40/80. Its fractional phase uses the floor number of batches as denominator and preserves the historical restart timing. The selected checkpoint is the earliest epoch attaining the highest validation subset accuracy at fixed threshold 0.5. Training proceeds through all epochs. The output stores a local `best.pt`, zero-based epoch history and validation-fitted `thresholds.json`. An interrupted new run can be restarted into a fresh directory. Existing directories are preserved.

## Evaluation

```sh
python -m priorbridge.runner evaluate --checkpoint runs/priorbridge-s43/best.pt --split validation --data-root data/classification_dataset --prepared private/prepared --device cuda --save-predictions --output private/val-s43
python -m priorbridge.runner evaluate --checkpoint runs/priorbridge-s43/best.pt --thresholds runs/priorbridge-s43/thresholds.json --split test --data-root data/classification_dataset --prepared private/prepared --device cuda --save-predictions --output private/test-s43
```

The primary metrics use 0.5 for every label. The secondary threshold is a single shared threshold fitted to validation OF1 on the grid 0.05–0.95 in steps of 0.01. Ties favor proximity to 0.5, then the lower threshold. Both the checkpoint and thresholds must be selected before test evaluation. Optional compressed prediction files contain sample-level data and are local working artifacts.

For an authorized historical checkpoint, `evaluate --help` describes `--paper-model`, `--paper-seed` and `--reference`. The evaluator matches the file to the bound checkpoint digest, checks the embedded identity, and restricts deserialization. Validation comparisons require matching ordered sample IDs and targets before checking raw logits at absolute tolerance 1e-5. Use `--require-paper-gpu` for a reference-workstation audit. Historical checkpoints and reference prediction files are private and are not distributed here.
