# Analysis guide

## Two ways to use the code

The [aggregate workflow](../results/README.md) reconstructs reported tables and [quantitative figures](Figures.md) without evaluating a model. The [private workflow](test_diagnostic.md) takes your own selected weights and predictions from the [training and evaluation commands](../README.md). Keep output directories separate. Only the authors' historical artifacts can match the recorded artifact hashes.

## Static parameterization

For the study's free embedding E and single linear residual message, define C = E + A E Wᵀ for a fixed adjacency A. For any other static adjacency, choosing E′ = C and W′ = 0 reproduces the deterministic input to the shared downstream head. The reverse construction is identical. This argument requires a free embedding, admissible zero message weights and no other use of A, E or W affecting scores. It applies at inference to a trained LSR. Its 37 registered parameters include six masked diagonal entries. This count describes training parameters.

With G = ∂L/∂C and A fixed, ∂L/∂E = G + Aᵀ G W. The gradient can therefore couple different labels even when the inference families coincide. `python -m analysis.check_static_family` checks both directions and two derivatives in float64. Any effect on optimization or calibration requires separate evidence.

## Frozen versus independent comparisons

- The primary frozen test contrast is A minus C on exact-set accuracy. B is the conditional mean of the donor residual under uniform derangement, applied before ReLU and row normalization. C uses five realizations and averages the resulting metrics within each model seed. The two operations can give different results because of normalization, thresholding and aggregation.
- A minus B and B minus C are secondary descriptions. C minus D averaged +0.627 points on test. The cost of losing the match is relative to A. A mismatched residual can still help relative to zero.
- A was used for checkpoint selection on validation. Both selection and split composition may affect the smaller test contrast. Neither split supplies a clean estimate of the cause of attenuation.
- Independently trained PriorBridge and LSR differ in conditioning, parameterization and capacity. Use Table 4 and S2 for the matched-seed comparison. The practical criterion required a mean difference of at least 0.50 points and agreement in at least four of five seeds. A miss does not establish equivalence.
- The paired intervals use the sample SD of the five seed differences. In S3.8, four seeds remain in each leave-one-out interval. The retrospective two-sided sign check assumes joint sign invariance conditional on magnitudes. It counts two extreme patterns among 32. Neither patches nor derangements increase the number of independent training seeds.

## Model complexity and timing

The seven archived configurations used randomly initialized models and synthetic 224 × 224 inputs on an RTX PRO 5000 Blackwell. Both TF32 flags were disabled. There were 50 warm-up forwards and 300 measured forwards at batch sizes 1, 16 and 64. A separate synthetic pipeline reference used a 320 × 320 RGB buffer with resize, center crop and transfer, 15 warm-ups and 100 timings. Deployment latency remains unmeasured.

The [benchmark](../analysis/efficiency.py) separates CUDA-event timings from wall-clock latency and computes throughput from batch size and latency. PyTorch FLOPs, fvcore MACs and optional THOP counts depend on operator coverage. Table S9 reads the recorded counters and timings. It includes no extrapolated LSR or ASL-Mean measurements.
