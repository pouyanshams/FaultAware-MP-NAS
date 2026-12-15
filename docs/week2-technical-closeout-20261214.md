# TinyFault Week 2 technical closeout

**14 December 2026 · Week 2 remains open.** This edition updates the [previous closeout](week2-final-closeout-report.md) and [progress report](week2-progress-report.md). The historical reports retain their original bytes. The [weekly briefing](../output/pdf/tinyfault-week2-20261214.pdf), [machine-readable evidence](../results/week2-remediation-20261214/final/evidence.json), [aggregates](../results/week2-remediation-20261214/final/aggregates.csv) and [manifest](../results/week2-remediation-20261214/SHA256SUMS.txt) accompany this edition.

The authority is [the December 2 plan](../../week2-plan.md), SHA-256 `92dd4c33839fbd26cb8c0c8fe369dd6ccf0a3fd7245a268a968d0713951bc9b3`, sections 3–7. Its completion rule requires all seven deliverables. The owner permits explicit practical deviations for close numerical comparisons. This review keeps strict outcomes visible.

| Item | Disposition | Decision and consequence |
|---|---|---|
| D1 | FAIL | FP32 folding passes M4. Accept limited deviations for M1, M2 and M5. M3 has a material pointwise discrepancy. M1 training stability also failed. |
| D2 | FAIL | Original float comparison passes 9 of 40. A separate deployment-aware path raises the reviewed count to 39. M2 Q2 seed 4 remains an open failure. |
| D3 | BLOCKED | Four trained Q1 medians pass exact parity. M1 lacks a selectable trained checkpoint. |
| D4 | PASS | All seven tests retain intact evidence. |
| D5 | FAIL | 40 of 50 completed. M1 has ten blocked slots. M3 and M5 miss Q1 quality. |
| D6 | PASS | The approved pilot and CPU measurements stand. The sizing estimate below specifies the workload and uncertainty. |
| D7 | ACCEPTABLE WITH DEVIATION | One-page briefing delivered. Current-window quota is verified. Previous-window billing is incomplete. |

## M1 stability gate and stopping point

The [production log](../results/week2-qat-production-20261211/kaggle-v4/runs/Q1/seed-0/training-process.log) ends after 1,056 updates at epoch-3 validation. Step 704 at epoch 2 is the persisted boundary. The old last checkpoint hashes to `0b68f8d30a3085d9c4c08749df32e859eb400c868f7b70353e93f21e57e7f1d9`. Its validation accuracy was 10.00%, following 9.72% in epoch 1. The rejected snapshot is unavailable. The logged ratio of 3.74567077803864e16 at stacks.0.first.0 channel 1 requires shift 56. The maximum is 30. The new regression reproduces that rejection. Capping the shift would corrupt the scale.

**Fresh CPU diagnostic.** [Protocol](../results/week2-remediation-20261214/gate.json) and [implementation](../results/week2-remediation-20261214/preflight.py) used Python 3.12.12, PyTorch 2.10.0 CPU and seed 0 initializer `be8a4bd394dd1290587fdce30ead2c5fc7811bb1f54e360685ed39b1c9dcee5a`. The loader verified the seed and scientific, split and preprocessing identities. W8/A8, batch 128, SGD 0.01, momentum 0.9, kernel decay 0.0005, 30-epoch cosine schedule, cross-entropy, no gradient clipping and the original EMA and STE were preserved. The diagnostic ceiling was three epochs. I set a separate safety stop at 15% accuracy or lower after refresh, or one-class collapse, to identify recurrence near ten-class chance. This adds no scientific acceptance threshold. No CUDA execution or claim of identical CUDA trajectory is involved.

| Check | Observation |
|---|---|
| First 48 updates | All 48 pre-update losses equal the retained CPU replay. Loss rose from 0.206812 at step 1 to 5.056150 at step 4 and 16.504463 at step 5. |
| Gradient and range | Global gradient L2 peaked at 126,208.87 at step 11. The peak latent-weight magnitude relative to its frozen channel limit reached 5,659× before the refresh. |
| First epoch refresh | At step 352 all 14 integer operations certified. Integer accuracy was 512/5,000 and float QAT accuracy 511/5,000. The integer graph predicted classes 0 and 1 on 4,190 and 810 images respectively, with zero predictions in eight classes. |
| Diagnostic agreement | 4,933/5,000 or 98.66%, gap 0.0002. This diagnostic contributes zero production rows. |
| Stop | FAIL at epoch 1 after validation, 210.45 s of CPU loop time. No further optimizer updates, production launches or held-out reads. |

[Per-step batches, gradients, momentum, ranges and scales](../results/week2-remediation-20261214/steps.jsonl) · [Gate outcome](../results/week2-remediation-20261214/stability.json) · [Diagnostic pre-validation snapshot](../results/week2-remediation-20261214/prevalidation-352.pt). This snapshot supports inspection only. It lacks a complete engine resume envelope.

**Diagnosis.** The first loss jump precedes integer failure. [Single-layer controls](../results/week2-closeout-20261213/early/interventions.json) showed that updating stacks.2.first.0 alone at step 4 raised same-batch loss from 5.056 to 13.632. The [earlier CPU backward trace](week2-m1-d6-readiness-report.md) from the damaged state localized large amplification to folded residual convolutions. At CPU step 745 the gradient norm reached 3.76e12 with a correctly summed shortcut and a momentum update consistent with SGD. The identity STE passes gradients even when stored codes saturate. Latent parameters can therefore diverge while the stored output stays finite. This explains the recurrent failure mechanism. Neither the initiating CUDA coordinate nor the separate scales at step 1,056 can be recovered.

There is no demonstrated recipe-preserving fix. A norm cap changes optimization, masking gradients changes the STE, and freezing the observer changes the calibration schedule. The old norm-10 probe reached only 63.16% accuracy and 96.44% agreement after 48 updates. The gate ended the conditional GPU authorization for this trajectory. A new scientific decision would be required for a changed recipe. Preserve the old run, restart from the matching FP32 initializer if an amendment is agreed, and require stability through epoch 3 before releasing the other seeds. Recheck quota and one-device visibility immediately before any authorized launch. The ten slots and trained M1 parity remain blocked.

## D1 · Folding and practical impact

The [module](../src/tinyfault/qat/model.py) supports per-layer W2/W4/W8 and A4/A8/A16 with [identity STE, 100-point per-channel MSE search at each epoch, 0.99 EMA observers and derived int32 bias](../src/tinyfault/qat/quantizers.py). The five-model folding test and width, configuration, initialization and recovery tests passed. The strict comparison is maximum absolute output error ≤ 1e-5 against the original unfused FP32 model.

[Repeated probe data](../results/week2-remediation-20261214/all-folds.jsonl) match archived reference, native and wide-coefficient output hashes for 25 seed checkpoints across 65 model/seed/probe combinations. The initial lookup covered only the first four models because M5 had a separate archived shard. The successful replay includes that shard. The [expanded validation check](../results/week2-remediation-20261214/impact.jsonl) uses all five seeds for every model other than M2, whose original real-input probe already covers all 4,445 inputs. Unit counts include all five seeds. The mean weights every output element equally.

| Model | Original real max | FP64 coefficients cast back, original probe max | Full validation max | Full mean absolute | Full validation effect | Strict / practical |
|---|---:|---:|---:|---:|---|---|
| M1 | 6.29425e-5 | 8.10623e-5 | 1.44005e-4 | 1.05724e-5 | 1/25,000 decisions changed, seed 0 gained 0.0002 accuracy | FAIL / ACCEPTABLE WITH DEVIATION |
| M2 | 3.05176e-5 | 2.67029e-5 | 3.05176e-5 | 1.83298e-6 | 0/22,225 changes | FAIL / ACCEPTABLE WITH DEVIATION |
| M3 | 0.0112181 | 0.0120540 | 0.0256252 | 1.43003e-5 | 6,155 clip scores, mean AUC loss 0.00000215 | FAIL / FAIL |
| M4 | 3.21865e-6 | 3.81470e-6 | 4.76837e-6 | 4.53257e-7 | 0/7,265 changes | PASS / PASS |
| M5 | 1.90735e-5 | 1.90735e-5 | 2.34842e-5 | 2.81737e-6 | 0/48,545 changes | FAIL / ACCEPTABLE WITH DEVIATION |

M3's worst coordinate is over 2,500 times the bound. The maximum absolute clip MSE change was 3.22e-5. Only seed 4 machine 04 changed anomaly-normal ordering, with 99.9957% pair agreement there. The AUC impact is small, but the original requirement protects individual outputs. I retained FAIL for that material pointwise error. M1's deviation applies only to folding.

The [coefficient and layer investigation](week2-d1-folding-resolution.md) confirms the per-output-channel scale γ/√(variance + ε) and bias β + (bias − mean) × scale. Rounding stored coefficients, redistributing multiplication into the dot product and eliminating the native FP32 rounding before normalization change accumulation. First differences occur at the first pair for all models. On the original worst seeds the first propagated crossings were M1 stem.0, M2 2.0, M3 0 and M5 9. No crossing occurred for M4. Higher precision during construction still fails on four models. The all-FP64 comparisons reach at most 1.4e-11. No alternative epilogue is counted.

The [new code sensitivity check](../results/week2-remediation-20261214/all_folds.py) recomputed clipping for both coefficient constructions. Across the 170 folded pairs, no selected grid indices changed. W8 codes changed at 3, 1, 2, 0 and 0 positions for M1–M5, respectively. W4 codes were unchanged. Many FP32 scales differ, so downstream training and integer outputs cannot be assumed identical under a switch. Leave the existing folded implementation, checkpoints and exports intact.

## D2 · Independent comparison

The original criteria are ≥99.9% matching validation decisions and absolute primary metric difference ≤0.001. The archived M3 adaptation checks both reconstruction windows within one code and mean machine pair ordering at ≥99.9%, with the same AUC difference bound. The appendix reports each comparison. M2 uses Top-1 only. Macro-F1 has no acceptance role there.

| Model | Original Q1 / Q2 passes | Reviewed Q1 / Q2 passes | Meaning |
|---|---|---|---|
| M1 | — | — | No completed production run |
| M2 | 0/5 · 0/5 | 5/5 · 5/5 | Deployment-aware evaluator shares simulator arithmetic |
| M3 | 0/5 · 0/5 | 5/5 · 5/5 | Supplemental reconstruction and ranking |
| M4 | 4/5 · 5/5 | 4/5 · 5/5 | Q1 seed 1 remains an original failure |
| M5 | 0/5 · 0/5 | 5/5 · 5/5 | Supplemental storage-boundary comparison |

The reviewed total combines nine original passes with 30 supplemental passes. The original total remains **9/40**. There is no finding that changes the float contract. The [independent CPU implementation](../results/week2-remediation-20261214/independent.py) shares the network topology and domains. It reconstructs codes and bias, bounds exact integer dots in binary64, independently computes Q31 high rounding, signed power-of-two rounding, zero-point addition, clipping, ReLU and pooling. It checked the complete validation splits below with zero simulator disagreements at any stored boundary. M2 hashes match all 12 archived tensors on each checked checkpoint. This tests the simulator independently of its arithmetic helpers. It does not replace the required comparison against float QAT.

| Validation case | Original agreement | Absolute metric gap | Signed-mean-only diagnostic | First prefix to change an original disagreement |
|---|---:|---:|---:|---|
| [M2 Q1 seed 1](../results/week2-remediation-20261214/M2-Q1-1.json) | 4,413/4,445 | 0.000225 | 4,417/4,445 | Convolutions on 16 cases, pool on 16 |
| [M2 Q2 seed 4](../results/week2-remediation-20261214/M2-Q2-4.json) | 4,390/4,445 | 0.000225 | 4,376/4,445 | Convolutions on 46 cases, pool on 9 |
| [M4 Q1 seed 1](../results/week2-remediation-20261214/M4-Q1-1.json) | 1,450/1,453 | 0.000680 | 1,452/1,453 | Mean pool on all three |

Each prefix substitutes the actual stored integer output at one boundary and runs the remaining float suffix. The first changed prediction localizes a decision transition. Later layers can reverse it. Local counts use identical inputs. The first convolution already differs for every case. For M2 Q2 seed 4 all 807,988 local first-convolution code differences arise between direct rounding and fixed-point double rounding. Subsequent convolutions show smaller FP32 effects too. Mean pooling adds 247,334 local differences across the full split by rounding on the input lattice before rescaling. The first decision flips occur at 0.0 (14), 2.0 (22), 3.0 (5), 4.0 (4), 7.0 (1) and 11 (9). The signed-mean probe changes 31 decisions overall and worsens agreement. Saturation and fused clamps match the independent arithmetic.

**M2 Q2 seed 4 stays OPEN / FAIL.** The [original receipt](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac/tinyfault-m2-q2-s4-resume-ea3rez/production/M2/Q2/seed-4/d2-agreement.json) retains SHA-256 `c53885127d814c48066e6c53d6f1eb24464681784a29f6aa1ea6322a60ca43d0`. Agreement is 98.7627%, with 55 disagreements and four allowed. Float accuracy is 0.91833521 and integer accuracy 0.91856018. The metric gate passes. The [separate reviewed result](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/validation-verification.json) matches 4,445/4,445. The CPU reproduction provides per-example witnesses, while the original receipt alone cannot establish historical GPU per-example identity.

**M4 Q1 seed 1 is ACCEPTABLE WITH DEVIATION for practical validation impact only.** Strict FAIL remains. The three SITTING examples are subject/21/train/4013, subject/21/train/4021 and subject/28/train/6492. The first example scales accumulator 348 to 1.49634 in float. The high multiply yields 192 and the second rounding takes 192/128 to 2, producing −126 versus −127. The other first-layer witnesses differ by one code as well. Both max pools add zero local errors. Mean pool 6 contributes 24, 25 and 30 local differences on these examples. SITTING correct predictions fall from 185/257 to 184/257 with the net error going to STANDING. The macro-F1 loss is 0.0680 points. Two opposite changes under the signed-mean probe leave its confusion matrix unchanged. One mismatch at index 719 remains. The diagnostic clears both numerical gates because 1,452 matches suffice, but changes the comparator. Keep the original result, flag the localized class impact and retain seed-4 parity separately. No genuine implementation defect was found.

## D3 and D4 · Reused evidence

The [reconciliation script](../scripts/week2_original_closeout.py) recomputed Q1 median seeds from original Parquets and matched the selected checkpoint, model bytes, comparison receipt, selection hash and pinned runner. The existing [comparison script](../scripts/validate_tflm.py) uses the reference host kernels with double rounding. Each comparison is bit-identical at intermediate and final tensors. No comparison was rerun.

| Model | Median seed | Best epoch | Validation units | Result |
|---|---:|---:|---:|---|
| M1 | — | — | — | BLOCKED. Preliminary initializer parity with zero updates cannot qualify. |
| [M2](../results/week2-m1-m2-resolution/m2-trained-tflm/parity.json) | 1 | 10 | 1,000 | PASS |
| [M3](../results/week2-qat-production-20261211/final-d3/M3/parity.json) | 0 | 20 | 1,000 clips / 340,000 windows | PASS |
| [M4](../results/week2-qat-production-20261211/final-d3/M4/parity.json) | 4 | 1 | 1,000 | PASS |
| [M5](../results/week2-qat-production-20261211/final-d3/M5/parity.json) | 4 | 9 | 1,000 | PASS |

For D4 only integrity checks were performed. Seven source/report entries and nine archived artifacts match the [D4 checksums](../results/week2-d4-cpu-20261211/SHA256SUMS.txt). The [original evidence](week2-d4-technical-report.md) covers zero-fault identity, independent BER, stuck bits, uniform burst lengths, repeatability, shortcut equality and placement after requantization and fused ReLU before consumers. The four independent tests over 1.6 million bits each have p-values 0.93024, 0.52359, 0.01327 and 0.72619, all above 0.01. No library edit or fault run occurred.

## D5 · Production and recipe review

The next table comes from the original five-seed FP32 results and 40 completed production Parquets. Metrics are validation mean ± sample SD. Δ is the signed change from FP32. Q1 permits a loss of 0.01. Q2 is descriptive. No cohort mean exceeds the five-point Q2 review trigger.

| Model / metric | FP32 | Q1 | Q1 Δ | Q1 gate | Q2 | Q2 Δ |
|---|---:|---:|---:|---|---:|---:|
| M1 accuracy | 0.894560 ± 0.003573 | 0/5 | — | BLOCKED | 0/5 | — |
| M2 accuracy | 0.933948 ± 0.001086 | 0.933228 ± 0.001671 | -0.000720 | PASS | 0.916130 ± 0.006852 | -0.017818 |
| M3 mean AUC | 0.830460 ± 0.005344 | 0.808915 ± 0.005071 | -0.021545 | FAIL | 0.810713 ± 0.044301 | -0.019746 |
| M4 macro-F1 | 0.966584 ± 0.007544 | 0.963088 ± 0.014899 | -0.003496 | PASS | 0.965363 ± 0.006684 | -0.001220 |
| M5 macro-F1 | 0.365619 ± 0.024791 | 0.351010 ± 0.028154 | -0.014609 | FAIL | 0.346313 ± 0.031951 | -0.019306 |

All completed runs start at the corresponding seed, use W8/A8 or W4/A8 with no overrides, constant Adam 0.0001 and no gradient clipping. M3 uses MSE for 20 epochs at batch 512. M5 uses train-frequency-weighted cross-entropy for 15 epochs at batch 256. The integer validation winner is retained. The [previous class and seed records](week2-remaining-issues-investigation.md) and [new validation-only checks](../results/week2-remediation-20261214/impact.py) support this review.

### Where quality changes

For each Q1 winner, two read-only diagnostics run a separate copy of the folded graph. The first loads its trained latent weights with FP32 arithmetic. The second rounds just those weights with the stored W8 scales. Both preserve the original folded biases, which were checked for equality. The last two columns are the retained float fake-quant and integer measurements. These diagnostic paths supply evidence about where the gap is visible. They do not measure counterfactual training outcomes.

| Model | Original FP32 | Folded FP32 | Trained latent FP32 | W8 weights only | Original QAT | Integer |
|---|---:|---:|---:|---:|---:|---:|
| M3 | 0.830460 | 0.830458 | 0.799193 | 0.801239 | 0.808876 | 0.808915 |
| M5 | 0.365619 | 0.365619 | 0.348873 | 0.349211 | 0.352270 | 0.351010 |

**M3.** All five paired Q1 differences are negative. Seed 3 loses 0.032464 AUC. Machine 04 loses 0.033830 on average and 0.054823 on that seed. The deficit is evident in the learned reconstruction weights. Reintroducing quantization partly recovers AUC, and the final integer path adds only 0.000039 on average. Q2 variance is pronounced, with seed 4 losing 0.094990 on mean AUC and 0.128831 on machine 01. The average Q1 loss exceeds the allowance by 0.011545. Treat this as a material ranking problem.

**M5.** Seeds 0 and 4 improve in Q1. Seed 1 loses 0.040516 macro-F1. Class N loses 0.035886 on average and 0.127974 on seed 3. In seed 3 the N→S false positives rise from 165 to 2,387 to 2,396 across the original FP32, QAT and integer paths. Validation support is 9,496/6/202/3/2 for N/S/V/F/Q, with only N/S/V/F included in macro-F1. Integer conversion contributes another 0.001260 mean loss. Q2 seed 3 loses 0.050452 overall and seed 1 loses 0.117333 for V. The Q1 mean misses the gate by 0.004609. The label-specific shifts and sparse support make a waiver difficult to defend despite seed variability.

Neither model shows M1-like nonfinite or checked-arithmetic collapse. The learned weights already express the main deficits under the frozen recipe. The observations cannot isolate the effects of QAT adaptation, optimization and clipping, or prove that the losses are inevitable. No specific evaluation defect explains them. Retain the five-seed failures. Before any new training, determine whether to authorize a paired, single-factor study of reconstruction clipping for M3 or class weighting for M5. Keep these campaigns on hold. No new cohort or held-out evaluation was performed.

## D6 · Results and resource sizing

The [approved method](week2-d6-methodology-approval.md) counts explicit checked-arithmetic rejection and associated unavailable examples. The [independent reconciliation](../results/week2-d6-production-20261213/direct-retention/independent-reconciliation.json) and [scientific report](../results/week2-d6-production-20261213/direct-retention/final-scientific-report.md) preserve the original nonzero runner exit and all trial outcomes. The CPU pilot used the trained M2 Q1 median seed 1, clean validation accuracy 0.932958. Each row has ten trials of 4,445 inputs. FM2 acts on activations and FM3 on W/B/Q parameters.

| Mode | BER | Accuracy given prediction | Availability | Correct / scheduled | Scheduled/s | Predictions/s |
|---|---:|---:|---:|---:|---:|---:|
| FM2 | 1e-5 | 0.929696 | 100% | 0.929696 | 26.78 | 26.78 |
| FM2 | 1e-4 | 0.888751 | 100% | 0.888751 | 26.05 | 26.05 |
| FM2 | 1e-3 | 0.429021 | 100% | 0.429021 | 12.15 | 12.15 |
| FM3 | 1e-5 | 0.838095 | 90% | 0.754286 | 41.82 | 37.64 |
| FM3 | 1e-4 | 0.520810 | 20% | 0.104162 | 54.75 | 10.95 |
| FM3 | 1e-3 | Undefined | 0% | 0 | 73.83 | 0 |

All 60 trials and 2,700 batches were finalized. Of 266,700 scheduled examples, 182,245 produced predictions, 855 had attributed checked rejections and 83,600 were unavailable in affected batches. Zero remain unresolved. Faster rejection at high BER reduces useful throughput. Accuracy conditional on zero predictions is undefined. No pilot rerun was used.

**Measured timing.** Timed batches took 9,502.904 s combined. The CPU runner took 17,537.776 s through sealing, leaving 8,034.872 s outside the batch timers. This yields 15.21 scheduled and 10.39 predicted examples/s end to end. The M2 T4 resume consumed 1,249.984 quota seconds including 1,156.864 worker seconds. The 93.120 s difference supplies a setup and platform allowance per session. T4 training throughput cannot establish injected inference speed.

**Planning estimate only.** An M2 Q1 sizing workload across five seeds, two fault modes, three BERs, ten trials and 4,445 validation inputs would schedule 1,333,500 examples. Assume five serial single-GPU sessions, the same mix of outcomes, unchanged non-batch time per seed, and a timed rate multiplier r of 0.5–2 relative to CPU. This spans a twofold slowdown from host/device overhead to a twofold acceleration. It is an assumption, with no measured GPU speedup. The GPU runner is hypothetical. The retained CPU implementation needs zero GPU hours.

`GPU hours = 5 × (93.120 + 8034.872 + 9502.904 / r) / 3600`

That gives **17.9–37.7 GPU hours**, with 24.5 at equal rates. With no early savings and every condition running at half the slowest observed scheduled rate, the same workload takes approximately 72.3 hours. Neither range is a confidence interval or a quota reservation. Other models, fault modes, data transfers, retries and different trial counts require separate sizing. No Week 3 workload was launched.

## D7 · Quota, verification and preservation

| Resource | Evidence | Interpretation |
|---|---|---|
| New remediation | CPU preflight and validation, 0 of 11 authorized GPU hours used | No GPU worker or production attempt |
| [Earlier notebooks](week2-final-closeout-report.md) | M1 v2/v3/v4 logged 15.935, 15.794 and 338.518 s, M2 logged 15,734.383 s | 4.473508 h of overlapping console evidence across four runs, billing incomplete |
| [Historical account snapshot](week2-d5-production-results.md) | Recorded increase of 372.248 s around the M1 versions | Account-level observation only, overlaps prior notebooks |
| Ten M2 production Parquets | 13,182.678 T4-configured engine seconds | Includes CPU work and overlaps console/quota intervals |
| [First seed-4 attempt](../results/week2-m2-q2-s4-20261214.QyCdOK/authorized/seed4-partial-receipt.json) and [resume](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/session.json) | 2,788.425 + 1,249.984 = 4,038.409 s | 1.121780 verified quota hours |
| [Read-only Kaggle check](../results/week2-remediation-20261214/quota.json) | 4,038.409 of 108,000 s used, 0 reserved, 103,961.591 s remaining | Current window resets 19 December at 00:00 UTC |
| M3–M5 QAT and D6 | CPU | Zero Kaggle GPU hours |

The complete pre-reset quota ledger was unavailable. Adding console time to billing would invent a total. A previous-window account statement or per-session billing export is needed for exact attribution. This limitation accounts for the D7 deviation.

The [verification log](../results/week2-remediation-20261214/integrity.log) records 155 matching hashes, including D4, the prior folding work, the seed-4 resume and both D6 archives. The 4,778,027,959-byte D6 campaign archive is `b333de56bd04d4d1029216d6d6130b82b25519c34ac47fabb6e000b8aad5ec16`. Companion evidence is `6d8605abddd5cc52be5dd1c72a3726c3c5ea08440f224d88b0d946d900868b6c`. All 582 file members across 40 production backups and the M1 partial backup matched the retained files. Each completed row has a selected checkpoint, a separate last checkpoint and a matching test ledger. The [script](../scripts/week2_original_closeout.py) indexes 710 source hashes, including the input Parquets. PyArrow logged sandbox warnings while probing CPU cache sizes. All data reads and equality checks completed.

**51 CPU regressions passed.** [QAT and production](../results/week2-remediation-20261214/qat-tests.log) 21, [integer](../results/week2-remediation-20261214/integer-tests.log) 17, [deployment](../results/week2-remediation-20261214/deploy-tests.log) 10 and [new golden tests](../results/week2-remediation-20261214/goldens.log) 3. The [new tests](../tests/test_week2_numerics.py) lock shift rejection, the three M4 first-layer witnesses and signed average ties with a nonzero offset, scale change and saturation. No production model source, threshold or historical receipt was changed.

To recompute the evidence and cohort CSV from retained artifacts, run from the project root using the existing mlenv environment and an unused destination.

```sh
python scripts/week2_original_closeout.py results/week2-closeout-recheck
shasum -a 256 -c results/week2-remediation-20261214/SHA256SUMS.txt
```

## Appendix · All 50 planned identities

There are 40 unique completed run IDs, one interrupted ID and nine unstarted slots. Epoch is the selected best epoch for a completed run. M3 lists reconstruction then rank agreement. Reviewed entries are separate diagnostics. A dash means no separate measurement. The test column reads retained ledgers only. The JSON includes full checkpoint and backup digests, exact metrics and source paths.

| Slot | Run ID | Epoch | Validation | Archived test | Original agreement % | Original gap | Strict | Separate reviewed agreement % / gap |
|---|---|---:|---:|---:|---:|---:|---|---|
| M1 Q1 s0 | M1-s0-e963d1b831c4 | 2 saved | — | — | — | — | BLOCKED | — |
| M1 Q1 s1 | Unstarted | — | — | — | — | — | BLOCKED | — |
| M1 Q1 s2 | Unstarted | — | — | — | — | — | BLOCKED | — |
| M1 Q1 s3 | Unstarted | — | — | — | — | — | BLOCKED | — |
| M1 Q1 s4 | Unstarted | — | — | — | — | — | BLOCKED | — |
| M1 Q2 s0 | Unstarted | — | — | — | — | — | BLOCKED | — |
| M1 Q2 s1 | Unstarted | — | — | — | — | — | BLOCKED | — |
| M1 Q2 s2 | Unstarted | — | — | — | — | — | BLOCKED | — |
| M1 Q2 s3 | Unstarted | — | — | — | — | — | BLOCKED | — |
| M1 Q2 s4 | Unstarted | — | — | — | — | — | BLOCKED | — |
| M2 Q1 s0 | M2-s0-1959e9f5641d | 5 | 0.933633 | 0.913088 | 99.0326 | 0.002025 | FAIL | 100.0000 · 0.000000 |
| M2 Q1 s1 | M2-s1-7a740cc56d82 | 10 | 0.932958 | 0.923313 | 99.2801 | 0.000225 | FAIL | 100.0000 · 0.000000 |
| M2 Q1 s2 | M2-s2-7621c4494aa3 | 5 | 0.931834 | 0.925562 | 99.1001 | 0.001350 | FAIL | 100.0000 · 0.000000 |
| M2 Q1 s3 | M2-s3-9ac07384dc7d | 2 | 0.931834 | 0.925153 | 99.1001 | 0.000450 | FAIL | 100.0000 · 0.000000 |
| M2 Q1 s4 | M2-s4-b4453f61787d | 5 | 0.935883 | 0.930879 | 99.1226 | 0.001125 | FAIL | 100.0000 · 0.000000 |
| M2 Q2 s0 | M2-s0-f8adebf14dea | 1 | 0.922160 | 0.911043 | 98.6052 | 0.001125 | FAIL | 100.0000 · 0.000000 |
| M2 Q2 s1 | M2-s1-f3600bde7e8b | 2 | 0.915636 | 0.893865 | 98.9651 | 0.001350 | FAIL | 100.0000 · 0.000000 |
| M2 Q2 s2 | M2-s2-b99eae8e1e99 | 6 | 0.904612 | 0.892025 | 98.7627 | 0.000900 | FAIL | 100.0000 · 0.000000 |
| M2 Q2 s3 | M2-s3-6d44e865cb15 | 1 | 0.919685 | 0.911656 | 98.7402 | 0.001350 | FAIL | 100.0000 · 0.000000 |
| M2 Q2 s4 | M2-s4-81c3fc9d90ac | 1 | 0.918560 | 0.919018 | 98.7627 | 0.000225 | FAIL | 100.0000 · 0.000000 |
| M3 Q1 s0 | M3-s0-03dbe601dcb5 | 20 | 0.805799 | 0.784026 | 93.5268 / 99.9107 | 0.000011 | FAIL | 100.0000 / 100.0000 · 0.000000 |
| M3 Q1 s1 | M3-s1-85f17e36f3bc | 3 | 0.812536 | 0.785043 | 93.7330 / 99.9074 | 0.000086 | FAIL | 100.0000 / 100.0000 · 0.000000 |
| M3 Q1 s2 | M3-s2-68ea8590cced | 17 | 0.816040 | 0.789091 | 75.4633 / 99.8117 | 0.000225 | FAIL | 100.0000 / 100.0000 · 0.000000 |
| M3 Q1 s3 | M3-s3-2e1e642fda8c | 19 | 0.804822 | 0.781602 | 81.3982 / 99.9075 | 0.000064 | FAIL | 100.0000 / 100.0000 · 0.000000 |
| M3 Q1 s4 | M3-s4-eddad6d2c454 | 17 | 0.805375 | 0.784686 | 81.3535 / 99.8838 | 0.000001 | FAIL | 100.0000 / 100.0000 · 0.000000 |
| M3 Q2 s0 | M3-s0-7be74c1aee69 | 11 | 0.856308 | 0.839913 | 88.4618 / 99.6146 | 0.002195 | FAIL | 100.0000 / 100.0000 · 0.000000 |
| M3 Q2 s1 | M3-s1-2098431889f9 | 8 | 0.808187 | 0.786483 | 93.3337 / 99.4842 | 0.003177 | FAIL | 100.0000 / 100.0000 · 0.000000 |
| M3 Q2 s2 | M3-s2-427c25f0f93b | 17 | 0.809981 | 0.791028 | 83.3407 / 98.5832 | 0.004412 | FAIL | 100.0000 / 100.0000 · 0.000000 |
| M3 Q2 s3 | M3-s3-917101a1dae3 | 6 | 0.838884 | 0.818842 | 79.7831 / 99.0213 | 0.005290 | FAIL | 100.0000 / 100.0000 · 0.000000 |
| M3 Q2 s4 | M3-s4-8806f6fd0156 | 2 | 0.740208 | 0.715682 | 63.2422 / 99.6048 | 0.000442 | FAIL | 100.0000 / 100.0000 · 0.000000 |
| M4 Q1 s0 | M4-s0-0cfddd9a5037 | 5 | 0.963772 | 0.937106 | 100.0000 | 0.000000 | PASS | — |
| M4 Q1 s1 | M4-s1-97e54f242530 | 1 | 0.937124 | 0.932655 | 99.7935 | 0.000680 | FAIL | — |
| M4 Q1 s2 | M4-s2-78bc8d77aaf2 | 4 | 0.971753 | 0.939134 | 100.0000 | 0.000000 | PASS | — |
| M4 Q1 s3 | M4-s3-b2c4885f2163 | 15 | 0.971753 | 0.928168 | 100.0000 | 0.000000 | PASS | — |
| M4 Q1 s4 | M4-s4-d7b74ba554fd | 1 | 0.971038 | 0.932475 | 100.0000 | 0.000000 | PASS | — |
| M4 Q2 s0 | M4-s0-596b20061c8b | 18 | 0.959363 | 0.932310 | 99.9312 | 0.000666 | PASS | 99.9312 · 0.000666 |
| M4 Q2 s1 | M4-s1-4b58d03d3ab1 | 15 | 0.957089 | 0.930816 | 100.0000 | 0.000000 | PASS | 100.0000 · 0.000000 |
| M4 Q2 s2 | M4-s2-926cdb92c9c0 | 4 | 0.971753 | 0.935565 | 100.0000 | 0.000000 | PASS | 100.0000 · 0.000000 |
| M4 Q2 s3 | M4-s3-fa52764dc4fc | 15 | 0.968228 | 0.927232 | 99.9312 | 0.000703 | PASS | 99.9312 · 0.000703 |
| M4 Q2 s4 | M4-s4-2a7098566845 | 10 | 0.970385 | 0.927646 | 100.0000 | 0.000000 | PASS | 100.0000 · 0.000000 |
| M5 Q1 s0 | M5-s0-d780982376d6 | 9 | 0.361562 | 0.371995 | 99.1966 | 0.001144 | FAIL | 100.0000 · 0.000000 |
| M5 Q1 s1 | M5-s1-7fdedcdd715a | 10 | 0.313544 | 0.388985 | 98.3005 | 0.005290 | FAIL | 100.0000 · 0.000000 |
| M5 Q1 s2 | M5-s2-d0df795e7082 | 3 | 0.386153 | 0.373676 | 97.8886 | 0.006087 | FAIL | 100.0000 · 0.000000 |
| M5 Q1 s3 | M5-s3-cd85f4bb7495 | 2 | 0.332990 | 0.342239 | 97.7032 | 0.002644 | FAIL | 100.0000 · 0.000000 |
| M5 Q1 s4 | M5-s4-4c1e5a24c334 | 9 | 0.360800 | 0.394053 | 97.8680 | 0.001287 | FAIL | 100.0000 · 0.000000 |
| M5 Q2 s0 | M5-s0-24de7d1ad049 | 8 | 0.354086 | 0.339383 | 98.2181 | 0.015054 | FAIL | 100.0000 · 0.000000 |
| M5 Q2 s1 | M5-s1-bdfbf6b36b87 | 14 | 0.312850 | 0.354946 | 97.5693 | 0.010766 | FAIL | 100.0000 · 0.000000 |
| M5 Q2 s2 | M5-s2-b45c2134c6ed | 12 | 0.382665 | 0.317727 | 98.6301 | 0.001860 | FAIL | 100.0000 · 0.000000 |
| M5 Q2 s3 | M5-s3-027cc159cd31 | 9 | 0.313370 | 0.375847 | 98.1049 | 0.008374 | FAIL | 100.0000 · 0.000000 |
| M5 Q2 s4 | M5-s4-5b037e94489d | 8 | 0.368596 | 0.411406 | 96.6629 | 0.011364 | FAIL | 100.0000 · 0.000000 |
