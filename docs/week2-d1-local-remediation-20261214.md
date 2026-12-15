# TinyFault Week 2 • D1 local folding remediation

14 December 2026 · Apple Silicon arm64 · Python 3.12.12 · PyTorch 2.10.0 · CPU

**D1 remains open.** The December 2 plan requires folding BatchNorm into weights and biases before QAT. The strict gate is maximum absolute error ≤ 1e-5 against the original unfused FP32 model. The practical classifications use the owner's deviation policy. Every strict failure remains recorded. The [frozen plan](../../week2-plan.md) has SHA-256 `92dd4c33839fbd26cb8c0c8fe369dd6ccf0a3fd7245a268a968d0713951bc9b3`.

## Native fold

| Model | Max over all checked inputs | Full validation max | Full validation mean absolute | Strict | Practical classification |
| --- | ---: | ---: | ---: | --- | --- |
| M1 | 1.440048e-4 | 1.440048e-4 | 1.057237e-5 | FAIL | ACCEPTABLE WITH DEVIATION |
| M2 | 3.051758e-5 | 3.051758e-5 | 1.832978e-6 | FAIL | ACCEPTABLE WITH DEVIATION |
| M3 | 2.562523e-2 | 2.562523e-2 | 1.430028e-5 | FAIL | FAIL |
| M4 | 4.768372e-6 | 4.768372e-6 | 4.532565e-7 | PASS | PASS |
| M5 | 5.722046e-5 | 2.348423e-5 | 2.817371e-6 | FAIL | ACCEPTABLE WITH DEVIATION |

The maximum includes the original smaller and synthetic probes. M5's synthetic input sets its maximum. The validation means weight every output element equally. Counts below include all five seeds. [Numerical summary](../results/week2-d1-local-20261214/summary.json)

- M1 changed one of 25,000 decisions. The validation image `train/43845` has label cat. The original prediction favored horse by 3.98159e-5, while the fold favored cat by 2.38419e-7. The seed-0 accuracy increased by 0.02 percentage points. The deviation covers classification impact only. 109,222 of 250,000 logits exceeded tolerance. [Image identity and scores](../results/week2-d1-local-20261214/m1-decision.json)
- M2, M4 and M5 respectively changed zero of 22,225, 7,265 and 48,545 decisions. M4 also stayed within the pointwise limit.
- M3's mean AUC fell by 0.00000214823 over 6,155 clip scores. The maximum absolute clip MSE difference was 3.21753e-5. Machine 04 at seed 4 had a rank disagreement. The pointwise maximum reached 2,562.5 times the bound and 537,362,970 of 1,339,328,000 output elements exceeded it. A small AUC change alone cannot justify accepting this reconstruction error.

## What caused the M3 error

For each seed the original maximum recurred on the same batch, output coordinate and values. At seed 2, validation batch 899, window 10, coordinate 389, the original output was −3.789421797 and the native fold gave −3.815047026. The source path `test/normal_id_03_00000032.wav` belongs to the frozen **validation** split. All data access used that split's manifest membership.

Folding the first Linear–BatchNorm pair alone shifted this output by −0.026063919. Folding each later pair in isolation changed it by at most 0.000106812. The complete fold shifted it by −0.025625229. The affected window kept the same ReLU signs throughout, as did the worst windows of the other four seeds. At pair 21 → 22 the common-input maximum was 3.09944e-6 and the propagated maximum was 0.00788581. [Single-pair and prefix interventions](../results/week2-d1-local-20261214/worst-batches.json)

On that same batch the first pair's FP32 reference differed from the FP64 affine formula by up to 2.67552e-5. Rounding the stored folded coefficients contributed at most 6.36974e-7 in a wide dot. The native FP32 folded kernel differed from that wide dot by up to 3.34238e-5. These maxima can occur at different coordinates. The component tensors sum to the measured error. Even sending the ideal first-pair result rounded once to FP32 into the untouched suffix yielded a −0.008720875 final shift. Full FP64 folding on the five worst batches stayed within 2.49e-11. The original dot rounds before normalization, and redistributing its scale into the weights changes rounding throughout the reduction. Downstream layers amplify that perturbation. The measured behavior supports this numerical explanation and gives no evidence of a wrong axis, variance, epsilon or missing bias. [Arithmetic isolation](../results/week2-d1-local-20261214/isolation.json)

## Implementation and comparisons

Two [isolated implementations](../results/week2-d1-local-20261214/folds.py) construct ordinary FP32 affine weights and biases and replace each BatchNorm with identity. Both use the reference offset, computing β − μa with one final FP32 rounding, and add any pre-existing bias scaled by a. Here a = γ × reciprocal(sqrt(variance + ε)). The first computes W × a. The second computes (W × γ) × reciprocal(sqrt(variance + ε)). Each operation on weights rounds to FP32. Neither retains an output scale. The earlier affine epilogues remain outside the gate.

| Model | Native probe max | Reference constants | Gamma first | First divergent pair |
| --- | ---: | ---: | ---: | --- |
| M1 | 6.29425e-5 | 7.17640e-5 | 6.67572e-5 | stem.0 → stem.1 |
| M2 | 3.05176e-5 | 3.05176e-5 | 2.67029e-5 | 0.0 → 0.1 |
| M3 | 0.0112181 | 0.0113583 | 0.00980473 | 0 → 1 |
| M4 | 3.21865e-6 | 3.81470e-6 | 2.86102e-6 | 0.0 → 0.1 |
| M5 | 5.72205e-5 | 7.05719e-5 | 7.62939e-5 | 0.0 → 0.1 |

These are like-for-like maxima over the original 65 probe cases. The new candidates also ran on the 20 archived worst validation batches for M1, M3, M4 and M5. M2's probe already covers all 4,445 validation inputs per seed. The two M3 candidates reached 0.0254757 and 0.0256534 on the additional batches. These are lower bounds on their full-validation maxima. Both already fail. All 20 M4 candidate checks reproduced identical output hashes in a second process. [Layer, coefficient and output errors](../results/week2-d1-local-20261214/layers.jsonl)

No tested correction qualifies for a production change. Across 170 pairs, the first variant altered 4,049 FP32 bias entries while preserving the measured weight codes and scales. Gamma-first changed five W8 codes (2, 1, 1, 0, 1 by model) and many scales. W2 and W4 codes and all clipping grid choices stayed identical. This D1 initialization check cannot certify end-to-end integer equivalence. All production paths, historical receipts and scientific settings were preserved. [Per-pair code sensitivity](../results/week2-d1-local-20261214/code-sensitivity.json)

## Verification and reproducibility

The [input audit](../results/week2-d1-local-20261214/inputs.json) verified 134 files, 25 validation-selected FP32 checkpoints, 13 tensor identities, and local validation access. All 65 unfused output trace digests matched. For the [185 historical maxima](../results/week2-d1-folding-resolution/historical-comparison.json), the analysis checked each prior reproduction and linked 125 FP32-reference maxima to retained measurements. The other 60 are archived all-FP64 controls. The [full-validation results](../results/week2-remediation-20261214/impact.jsonl) and [original probe replay](../results/week2-remediation-20261214/all-folds.jsonl) were reused by hash. No additional held-out evaluation or production training ran.

**39 tests passed** across QAT, configuration, numerical controls and the new regressions. The initial local guard test encountered the CPU build's own CUDA rejection before its expected exception. The corrected test exercises the guard directly. The first preflight's dispatcher exclusion also blocked CPU operations, so the final worker uses an explicit device guard. A local Numba cache resolved a cache-path error. The M3 diagnostic now iterates over the reference suffix because slicing the model invoked its configuration constructor. These changes apply only to the local analysis. [Final test log](../results/week2-d1-local-20261214/regression-final.log)

At most two single-threaded numerical jobs overlapped. Peak single-worker RSS was 1.28 GiB and sampled available memory stayed above 2.64 GiB. The main comparison used 284.6 CPU seconds in 290.3 elapsed seconds. The scripts use process-local CPU controls and record samples every two seconds. [Resource samples](../results/week2-d1-local-20261214/compare-48974-usage.json)

For an independent replay, use a fresh output directory for the analysis scripts. Their output paths derive from the script directory and use exclusive creation. Use the repository root, the local mlenv interpreter, a writable NUMBA_CACHE_DIR, empty CUDA_VISIBLE_DEVICES, PYTORCH_ENABLE_MPS_FALLBACK=0 and one thread for OMP, MKL, OpenBLAS, Accelerate and Numba. Include the analysis directory, src, scripts, results/week2-d1-folding-resolution and tests on PYTHONPATH. Run preflight.py, compare.py, witness.py, isolate.py, decision.py, codes.py, regression.py and summarize_local.py in order. Verify this snapshot from the repository root with `shasum -a 256 -c results/week2-d1-local-20261214/SHA256SUMS.txt`.
