# TinyFault Week 2 D1 FP32 folding resolution

14 December 2026

**Both affine epilogues reproduced the original FP32 outputs bit for bit on all 65 comparisons in two CPU processes.** They preserve an output affine. The strict weight-and-bias folding gate still fails for M1, M2, M3 and M5 across the tested implementations. M4 remains a passing control.

The fixed acceptance limit is maximum absolute error **≤ 1×10⁻⁵** against the original unfused FP32 outputs. The Week 2 plan specifies folding BatchNorm into weights and biases before QAT. I evaluated the coefficient folds against that requirement and report the two output-affine alternatives with their own numerical verdicts. [Week 2 plan](../../week2-plan.md) · [Prior investigation](week2-remaining-issues-investigation.md) · [Machine-readable summary](../results/week2-d1-folding-resolution/summary.json)

## Scope and pinned evidence

The audit covers 25 original FP32 validation-selected checkpoints and 13 established probes, producing 65 model/seed/probe comparisons per method. The real validation inputs per seed are 128 CIFAR-10 images, 4,445 retained Speech Commands MFCC tensors, 2,720 windows from eight ToyCar clips, 64 HAR windows and 256 MIT-BIH beats. The earlier smaller probes and synthetic fixtures remain part of the maximum-error decision. Each archived probe matched its pinned tensor SHA-256, shape and ordered IDs. [Original D1 audit](week2-d1-technical-report.md) · [Verified input identities](../results/week2-d1-folding-resolution/run-1/environment.json)

The original audit archive retains summaries, selected output witnesses and per-layer errors. Complete archived output arrays were unavailable for a byte-by-byte file comparison. The checker used the original model and CPU execution in memory on the pinned checkpoints and tensors, and verified the historical maximum-error measurements that use the FP32 reference. No new reference arrays were saved. All 185 historical values are preserved. The current runs reproduced **125/125** FP32-reference maxima. The other 60 are retained all-FP64 comparisons that the prior investigation independently reproduced. New trace digests compare the separate executions in this investigation. [Historical comparison](../results/week2-d1-folding-resolution/historical-comparison.json)

## Numerical derivation and cause

Let (z=W x+b) be the affine output, (v) and (mu) the running variance and mean, (epsilon) the fixed epsilon, and (gamma,eta) the BatchNorm parameters. In real arithmetic the transformation is exact.

[
a=rac{gamma}{sqrt{v+epsilon}},qquad
W_f=aW,qquad
b_f=(b-mu)a+eta,qquad
y=W_f x+b_f.
]

For grouped and depthwise convolutions, the scaling applies to each output channel across its existing kernel entries. Biasless convolutions use (b=0). The SAME_UPPER padding, grouping, dilation, stride and residual inputs are preserved. All 170 production pairs use (epsilon=0.001). Historical FP64 coefficient checks cover weight, bias, running mean, variance and epsilon for every pair. [Historical parameter checks](../results/week2-closeout-20261213/d1/bn-parameters.csv)

On the pinned arm64 PyTorch build, the unfused path first rounds (z) to FP32 through the native convolution or linear kernel. The BatchNorm operation agrees with these steps on the observed tensors.

1. Add epsilon in FP32, evaluate reciprocal square root through FP32 square root and reciprocal, and multiply by gamma in FP32.
2. Form (c=operatorname{round}_{32}(eta-mu a)) with one final rounding for the product-plus-offset expression.
3. Compute (operatorname{round}_{32}(operatorname{round}_{32}(z,a)+c)) with separate multiply and addition.

The affine epilogue implements this order. It uses FP64 to evaluate the product-plus-offset before the FP32 conversion. In the archived value ranges this reproduces the observed offset. This describes measured behavior for the tested CPU wheel. PyTorch kernels on another architecture or with another tensor layout may make different rounding choices. [Epilogue and coefficient implementations](../results/week2-d1-folding-resolution/candidates.py)

The fully folded dot instead starts from rounded (W_f) and (b_f). It removes the original FP32 boundary at (z) and changes the terms presented to the dot kernel. The installed native Conv2d folding helper also evaluates the folded bias using (((b-mu)	imesoperatorname{rsqrt}(v+epsilon))	imesgamma+eta), with FP32 rounding between operations. The native Linear helper computes the scale first. Fusing the final activation multiply and add shifts the rounding point again. Common-input measurements locate the first differences without downstream errors, and propagated measurements show how the differences accumulate. [Per-pair execution and witness records](../results/week2-d1-folding-resolution/run-1/measurements.jsonl)

For M1 seed 3’s stem on identical rounded affine inputs, changing to division for alpha altered 13,356 activations, rounding the offset product early altered 6,371, and contracting the output multiply and add altered 34,388 with max error 9.53674e-07. The measured ordering matched exactly. These interventions isolate arithmetic even before the first folded convolution error. The widened-dot control then isolates accumulation with identical stored folded coefficients, while separate bias isolates bias placement and channels-last isolates the 2D layout path.

## Candidate implementations

| Candidate | Arithmetic and stored parameters | Scope |
|---|---|---|
| Native | Existing FP32 Conv/Linear–BN folding and original memory layout. | Production baseline |
| FP64 coefficients | Compute (W_f,b_f) in FP64, cast to FP32, then use the native FP32 affine. | Full FP32 fold |
| FP32 division | Compute gamma divided by FP32 square root and round the product-plus-beta once after FP32 (b-mu). | Full FP32 fold |
| Separate bias | Use identical stored native folded coefficients. Run the dot without bias and add the folded bias explicitly. | Full FP32 fold |
| Channels-last | Use identical native folded coefficients. Run applicable 2D layers with channels-last weight and input strides, then restore contiguous output. Conv1d and Linear keep native layout. | Full FP32 fold |
| Widened dot | Use exactly the stored FP32 coefficients of the FP64-coefficient arm, widen the dot and bias addition to FP64, then round the affine result once to FP32. | Accumulation control using FP64 affine arithmetic |
| FP32 affine epilogue | Keep original affine coefficients and replace BatchNorm with precomputed scale and offset at the original rounding boundary. | Inference candidate with an output affine |
| Power-of-two epilogue | Move (s=2^{lfloor log_2 |a|
floor}) into the weights and original bias. Apply (a/s) and (c) after the rounded affine. Use (s=1) for zero gamma. Check that the coefficient scaling is lossless in FP32. | Partial coefficient fold with an output affine |

A power-of-two factor commutes with rounding for operations that remain in range with ordinary normalized numbers and the same accumulation order. The residual multiplier compensates it mathematically. Extreme magnitudes, denormals, or a backend that changes its execution path can break that property at inference time. The binary-factor transform is a useful candidate for a CPU backend that supports an output affine. The measured result does not establish a general bit-exact convolution theorem or a production QAT integration. [Candidate code](../results/week2-d1-folding-resolution/candidates.py) · [Widened dot](../results/week2-d1-folding-resolution/wider_dot.py)

## Model-level results

The table gives maximum absolute output errors over **every** established probe and seed. The decision uses the maximum, including the smaller and synthetic probes. The best measured method can vary by model. PARTIAL means the best full FP32 method improved on the native maximum but still missed the limit. FAIL means the tested FP32 alternatives did not lower the native maximum. M1’s widened-dot improvement used FP64 affine arithmetic.

| Model | Native | FP64 coefficients | FP32 division | Separate bias | Channels-last | Widened dot | FP32 epilogue | Power-of-two epilogue | Full FP32 fold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| M1 | 6.29425e-05 | 8.10623e-05 | 8.01086e-05 | 6.98566e-05 | 6.29425e-05 | 5.34058e-05 | 0 | 0 | **FAIL** |
| M2 | 3.05176e-05 | 2.67029e-05 | 3.43323e-05 | 2.67029e-05 | 5.34058e-05 | 2.67029e-05 | 0 | 0 | **PARTIAL** |
| M3 | 0.0112181 | 0.012054 | 0.0107427 | 0.0104408 | 0.0112181 | 0.012372 | 0 | 0 | **PARTIAL** |
| M4 | 3.21865e-06 | 3.8147e-06 | 3.8147e-06 | 3.8147e-06 | 3.21865e-06 | 3.8147e-06 | 0 | 0 | **PASS** |
| M5 | 5.72205e-05 | 6.86646e-05 | 5.34058e-05 | 5.34058e-05 | 5.72205e-05 | 6.48499e-05 | 0 | 0 | **PARTIAL** |

The following full-fold metrics use the broad real validation probe and the candidate with the smallest maximum across all established probes. Relative error is (|y-y_mathrm{ref}|/max(|y_mathrm{ref}|,10^{-12})). Mean errors weight each output element equally. Weight and bias errors are maximum absolute deviations from the independent FP64 formula, across all normalization pairs and five seeds. The intermediate column excludes final graph outputs. Relative error can be large near zero and plays no role in the D1 acceptance gate.

| Model | Best full FP32 method | Real max abs. | Real mean abs. | Real max relative | Weight max abs. | Bias max abs. | Worst real intermediate |
|---|---|---:|---:|---:|---:|---:|---:|
| M1 | Native | 6.29425e-05 | 1.03684e-05 | 0.030277 | 2.70821e-07 | 7.56228e-07 | 0.000711441 |
| M2 | FP64 coefficients | 2.67029e-05 | 1.92165e-06 | 0.926354 | 4.69526e-07 | 1.18564e-07 | 2.76566e-05 |
| M3 | Separate bias | 0.0104408 | 1.30697e-05 | 0.120882 | 7.30121e-07 | 1.39734e-06 | 0.0104408 |
| M4 | Native | 3.21865e-06 | 4.2965e-07 | 0.000481259 | 7.42261e-08 | 2.85476e-07 | 5.00679e-06 |
| M5 | FP32 division | 1.85966e-05 | 2.80261e-06 | 0.0178224 | 6.76128e-07 | 1.12267e-06 | 1.85966e-05 |

| Model and worst real seed | First divergence | First local divergence | First error above limit |
|---|---|---|---|
| M1 seed 3 | `stem.0 -> stem.1` (3.02792e-05) | `stem.0 -> stem.1` (3.02792e-05) | `stem.0 -> stem.1` (3.02792e-05) |
| M2 seed 0 | `0.0 -> 0.1` (1.14441e-05) | `0.0 -> 0.1` (1.14441e-05) | `0.0 -> 0.1` (1.14441e-05) |
| M3 seed 4 | `0 -> 1` (5.6982e-05) | `0 -> 1` (5.6982e-05) | `0 -> 1` (5.6982e-05) |
| M4 seed 0 | `0.0 -> 0.1` (1.90735e-06) | `0.0 -> 0.1` (1.90735e-06) | None |
| M5 seed 1 | `0.0 -> 0.1` (2.86102e-06) | `0.0 -> 0.1` (2.86102e-06) | `_12` (1.85966e-05) |

**M3 shows strong propagation.** At seed 2’s decoder pair 21 → 22, the common-input maximum was 4.29153e-06, versus 0.00467946 with each branch’s own input. Widening the dot increased the worst M3 final error from 0.0112181 to 0.012372. A more precise dot need not match an FP32 reference that rounded its original dot earlier. The all-FP64 comparisons independently support the algebra. [Retained all-FP64 controls](../results/week2-closeout-20261213/d1/summary.json)

**The choice of backend path matters.** The channels-last M2 maximum was 5.34058e-05 with identical effective coefficients. Widening M2’s dot yielded 2.67029e-05, still outside the gate. M5’s widened dot reached 1.71661e-05 on the expanded real probe and 6.48499e-05 across all probes. M4’s native maximum remained 3.21865e-06. The full-layer files show per-seed common-input and propagated errors, including the coefficient-equivalent changes. [Full layer measurements](../results/week2-d1-folding-resolution/run-1/measurements.jsonl)

For both output-affine candidates, all first-divergence fields were empty and all output and intermediate errors were zero in the two CPU replays. Their effective real-arithmetic coefficient differences from the FP64 folding oracle are available alongside the full-fold results. The epilogue’s exact outputs follow from retaining the original rounding point. [Coefficient errors](../results/week2-d1-folding-resolution/run-1/coefficients.jsonl)

| Model | Effective weight max abs. | Effective bias max abs. | Output max abs. | Numerical result |
|---|---:|---:|---:|---|
| M1 | 2.29607e-07 | 4.87504e-07 | 0 | PASS |
| M2 | 5.9398e-07 | 3.56983e-07 | 0 | PASS |
| M3 | 7.35308e-07 | 1.39734e-06 | 0 | PASS |
| M4 | 7.40331e-08 | 2.85476e-07 | 0 | PASS |
| M5 | 6.31822e-07 | 1.12267e-06 | 0 | PASS |

## Repeatability and integration status

A second CPU process repeated the native and both epilogue implementations. The verification checks all 65 reference trace digests, exact coefficient error records, per-layer metrics and candidate output digests. The widened-accumulation process independently reproduced the same reference trace digests. Both M4 control repeats confirmed the remaining coefficient-fold and widened-dot results. The first collection stopped at the M5 witness because module registration order selected a later dense layer. I corrected the witness to use graph execution order and recollected the 15 M5 probe rows. Their traces match the independent repeat. [Independent execution](../results/week2-d1-folding-resolution/run-2/environment.json) · [Determinism checks](../results/week2-d1-folding-resolution/summarize.py)

To reproduce the comparisons from the repository root, use the CPU Python environment and fresh destinations. The historical comparison and report capture the exact environments and source hashes for the runs used here.

```sh
export PYTHONPATH="$PWD/src:$PWD/scripts"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
audit_work=$(mktemp -d)
export NUMBA_CACHE_DIR="$audit_work/numba"
audit_dir=results/week2-d1-folding-resolution
python3 "$audit_dir/replay.py" "$audit_work/primary"
python3 "$audit_dir/replay.py" "$audit_work/repeat" --methods native fp32_epilogue power_of_two_epilogue --no-witnesses
python3 "$audit_dir/wider_dot.py" "$audit_work/wide" --no-witnesses
```

The regression suite passed 27 tests, including eight new candidate and audit tests for zero and negative gamma, epsilon handling, existing bias, grouped SAME_UPPER layout, exact coefficient scaling, FMA versus separate rounding and widened accumulation with fixed stored coefficients. SHA-256 records cover original inputs and new outputs. The original implementation, checkpoints, receipts, frozen QAT configurations and the M2 seed-4 D2 receipt were verified against their recorded hashes. The Git index and HEAD matched their starting state. [CPU test log](../results/week2-d1-folding-resolution/tests.log) · [Widened dot test](../results/week2-d1-folding-resolution/wider-test.log) · [Witness regression](../results/week2-d1-folding-resolution/witness-test.log) · [Integrity manifest](../results/week2-d1-folding-resolution/SHA256SUMS.txt)

**Next decision.** If the weight-and-bias requirement remains strict, keep the failing models open and require any new kernel to pass the same original probes. If an output affine is eligible for an inference-only target, review the candidate's backend coverage and integration contract separately. Integration that affects frozen QAT, a new production run and any held-out evaluation require separate authorization. Numerical success on the pinned CPU does not confer production approval.
