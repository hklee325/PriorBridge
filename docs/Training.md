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

The 55 runs comprise 11 model conditions and five seeds (43–47). The first nine conditions use `configs/protocol_a.json`. Their 45 historical identities appear in `results/run_bindings.csv`. LSR and ASL-Mean have a separate configuration each and share the original data and training settings. `configs/followup_bindings.json` records the ten additional checkpoint digests, zero-based selected epochs and validation artifact digests.

| Comparison | Registry ID |
| --- | --- |
| ResNet-50+BCE | `resnet50_bce` |
| ResNet-50+ASL (batch reduction) | `resnet50_asl` |
| MSF+BCE | `msf_bce` |
| ML-GCN-style+BCE (one-hot label inputs, controlled adaptation) | `mlgcn_resnet50_bce` |
| ML-Decoder+BCE (standard-head adaptation) | `ml_decoder_resnet50_bce` |
| Identity | `unified_graph_identity_bce` |
| Static-only | `unified_graph_prior_only_bce` |
| Dynamic-only | `unified_graph_dynamic_only_bce` |
| PriorBridge | `priorbridge_v2_static_anchor_bce` |
| Learnable static residual (LSR) | `v1_lsr_bce` |
| ResNet-50+ASL (element mean) | `resnet50_asl_mean` |

All conditions use randomly initialized ResNet-50 features. RGB inputs undergo a shorter-side resize to 224, a 224 × 224 crop and tensor conversion. Training uses random crops and horizontal flips with probability 0.5. Evaluation uses a center crop. ImageNet normalization is disabled.

### Follow-up comparisons

- `configs/v1_lsr_bce_protocol.json` selects the Static-only encoder and head with a shared residual matrix. A separate CPU generator initialized with the run seed draws 36 scores from a zero-mean normal distribution with standard deviation 0.02. The diagonal is cleared and masked. The raw scalar gate starts at zero. The correction is the product of the tanh gate and the off-diagonal tanh scores, added before ReLU and row normalization. The loss is mean BCE plus 0.0001 times the squared tanh gate. All images share one relation matrix at a given training step.
- `configs/resnet50_asl_mean_protocol.json` retains the original ASL classifier and per-label expression with negative and positive focusing exponents 4 and 1, clipping 0.05, epsilon 1e-8 and detached focal weights. The original ASL comparison divides the loss sum by the actual batch size. ASL-Mean divides it by the number of batch elements across all six labels. On the same logits and labels its loss and logit gradients are one sixth of the original ASL values. This ratio does not apply to BCE.

## Training

Each command starts one full CUDA run and requires a new output directory. The runner chooses the protocol from the model ID. An explicit `--config` must match the model, and follow-up protocols must retain the packaged settings.

```sh
python -m priorbridge.runner train --model priorbridge_v2_static_anchor_bce --seed 43 --data-root data/classification_dataset --prepared private/prepared --output runs/priorbridge-s43
python -m priorbridge.runner train --model v1_lsr_bce --seed 43 --data-root data/classification_dataset --prepared private/prepared --output runs/lsr-s43
python -m priorbridge.runner train --model resnet50_asl_mean --seed 43 --data-root data/classification_dataset --prepared private/prepared --output runs/asl-mean-s43
```

Use a distinct output directory for each model and seed. SGD runs for 150 epochs, with batch size 16, four workers, momentum 0.9, zero weight decay and no Nesterov acceleration. Each epoch has 576 batches, including a final batch of nine. The batch-wise cosine schedule ranges from 0.01 to 0.00001 over cycles of 10/20/40/80 epochs. The fractional phase uses one-based batch numbers divided by 575, the floor count of full batches. The first learning rate at a cycle boundary is computed before the restart.

The runner seeds Python, NumPy and PyTorch. A dedicated training loader generator uses the run seed. The sampler shuffles the balanced multiset with a NumPy seed sequence based on the run seed, zero-based epoch and multiset size. Deterministic algorithms run in warning mode. Equal seed numbers do not establish identical augmentation streams or deterministic GPU execution across implementations.

Selection retains the earliest epoch achieving the highest validation subset accuracy at threshold 0.5. Training continues through all epochs. `best.pt` stores the selected weights and identity. `history.jsonl` records zero-based epochs, training loss, final batch learning rate, current best epoch and seven validation scores. LSR also records gate, gradient and relation diagnostics. An interrupted public run can be restarted in a fresh directory. This compact runner omits the original workstation controls and resume state.

## Evaluation

```sh
python -m priorbridge.runner evaluate --checkpoint runs/priorbridge-s43/best.pt --split validation --data-root data/classification_dataset --prepared private/prepared --device cuda --save-predictions --output private/val-s43
python -m priorbridge.runner evaluate --checkpoint runs/priorbridge-s43/best.pt --split test --data-root data/classification_dataset --prepared private/prepared --device cuda --save-predictions --output private/test-s43
python -m priorbridge.runner evaluate --checkpoint runs/lsr-s43/best.pt --split validation --data-root data/classification_dataset --prepared private/prepared --device cuda --save-predictions --output private/lsr-val-s43
python -m priorbridge.runner evaluate --checkpoint runs/asl-mean-s43/best.pt --split validation --data-root data/classification_dataset --prepared private/prepared --device cuda --save-predictions --output private/asl-mean-val-s43
```

For the follow-up test exports, change `--split validation` to `--split test` and choose new private output directories. The primary scores in `metrics.json` use 0.5 for every label. `--save-predictions` creates a private `predictions.npz` containing per-sample data and records its SHA-256 in the metrics file. Keep these files local.

For the original nine models only, training also saves `thresholds.json` for an optional secondary analysis. Add `--thresholds runs/priorbridge-s43/thresholds.json` when evaluating that PriorBridge checkpoint to report both scores. The shared threshold maximizes validation OF1 on a grid from 0.05 to 0.95 in steps of 0.01. Ties favor proximity to 0.5, then the lower threshold. The primary scores and checkpoint selection remain fixed at 0.5. LSR and ASL-Mean use only the fixed threshold.

For authorized access to an original research checkpoint, supply both `--paper-model` and `--paper-seed`. The evaluator checks the bound SHA-256 and embedded identity and uses restricted deserialization. For validation only, `--reference` accepts a private prediction file. The evaluator verifies its digest for bound checkpoints, checks sample IDs and targets in order, then compares raw logits at absolute tolerance 1e-5. Use `--require-paper-gpu` to require the RTX PRO 5000 Blackwell workstation. The package includes no research checkpoints or per-sample prediction files. Compatibility code and synthetic checks alone do not establish historical training reproduction.
