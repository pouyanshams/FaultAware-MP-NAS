# TinyFault Week 2 remaining issues investigation

14 December 2026

D5 stands at **40/50**. M2 Q2 is **5/5 complete**. Its seed-4 frozen D2 result remains an **open, explicitly deferred failure** at 98.7627% prediction agreement. This investigation used archived evidence, CPU validation inference and synthetic unit fixtures. [M2 resume report](week2-m2-q2-seed4-resume-report.md) · [Results and SHA-256 evidence index](../results/week2-remaining-issues-investigation/investigation.json)

## 1. D1 FP32 folding

The frozen acceptance limit is maximum absolute error **≤ 1×10⁻⁵** at the model output. Each row uses the same validation inputs across all five original FP32 seeds. Maxima span all seeds and output elements. Mean absolute error weights every output element equally. Layer crossings use the output limit as a diagnostic marker. [Original D1 report](week2-d1-technical-report.md) · [Archived layer errors](../results/week2-closeout-20261213/d1/per-layer-errors.csv) · [Fold implementation](../src/tinyfault/qat/model.py)

| Model | Frozen validation inputs per seed | Max absolute error | Mean absolute error | FP64 fold cast to FP32 max | All-FP64 max | Frozen result |
|---|---|---:|---:|---:|---:|---|
| M1 | 128 CIFAR-10 images | 6.29425e-05 | 1.03684e-05 | 8.10623e-05 | 2.84217e-14 | Fail |
| M2 | 4,445 cached MFCC inputs | 3.05176e-05 | 1.83298e-06 | 2.67029e-05 | 4.26326e-14 | Fail |
| M3 | 8 ToyCar clips, 2,720 windows | 0.0112181 | 1.42083e-05 | 0.012054 | 1.39124e-11 | Fail |
| M4 | 64 HAR windows | 3.21865e-06 | 4.2965e-07 | 3.8147e-06 | 7.10543e-15 | Pass |
| M5 | 256 MIT-BIH beats | 1.90735e-05 | 2.74039e-06 | 1.90735e-05 | 3.4639e-14 | Fail |

The replay checked the retained checkpoint identities, official split and input tensor hashes, and all 170 coefficient comparisons. The independent formula uses scale γ/√(variance + ε), weight scaled per output channel and bias β + (original bias − running mean) × scale. It covers both existing and zero initial bias, grouped and depthwise layout, running statistics and epsilon. For each pair, the common-input comparison starts both paths from the unfused affine input. The propagated comparison carries each path's own activations forward. [Archived coefficient audit](../results/week2-closeout-20261213/d1/bn-parameters.csv)

| Model | First nonzero difference | First propagated error > 1e-5 on the worst-output seed | First common-input error > 1e-5 on that seed |
|---|---|---|---|
| M1 seed 3 | `stem.0 -> stem.1` (3.02792e-05) | `stem.0 -> stem.1` (3.02792e-05) | `stem.0 -> stem.1` (3.02792e-05) |
| M2 seed 3 | `0.0 -> 0.1` (9.53674e-06) | `2.0 -> 2.1` (1.14441e-05) | `4.0 -> 4.1` (1.33514e-05) |
| M3 seed 2 | `0 -> 1` (5.53131e-05) | `0 -> 1` (5.53131e-05) | `0 -> 1` (5.53131e-05) |
| M4 seed 0 | `0.0 -> 0.1` (1.90735e-06) | None | None |
| M5 seed 0 | `0.0 -> 0.1` (4.76837e-06) | `9 -> 10` (1.00136e-05) | `9 -> 10` (1.0252e-05) |

The replay matched all 185 archived maxima across the original FP32 and FP64 comparisons and the separate five-seed M2 real-input check. The earlier D1 technical report covered M2 with synthetic inputs. All five seeds exceed the limit on the retained real MFCC tensors. For M2 seed 3, the first same-input difference above the limit occurs at 4.0 → 4.1, while divergence already exceeds it at 2.0 → 2.1 when propagated. [Retained M2 folding comparison](../results/week2-closeout-20261213/M2.json)

**Cause.** Folding stores the scale inside the affine weights and combines the bias before execution. The unfused path rounds the affine output before BatchNorm. The two paths therefore round differently even on identical inputs. The all-FP64 results and matching coefficient checks support mathematical equivalence. FP32 coefficient storage contributes measurable error. For M3 seed 2, the output maximum from rounding the stored coefficients alone was about 3.18×10⁻⁴ when both paths executed in FP64. The unfused FP32 execution differed from its FP64 counterpart by about 1.21×10⁻². These maxima come from distinct comparisons and cannot be added to assign the final error. At M3 decoder pair 21 → 22, the archived common-input error was 4.29×10⁻⁶ and the propagated error was 4.68×10⁻³. Earlier rounding therefore accounts for much of the decoder discrepancy. [Archived D1 summary](../results/week2-closeout-20261213/d1/summary.json)

**Correction assessment.** No coefficient, grouping or bias bug explains these failures. Forming coefficients in higher precision and casting them to FP32 still fails all four affected models on their real probes. A different accumulation kernel is an implementation candidate only if it meets the same original gate against the pinned unfused FP32 reference. Using both sides in FP64 establishes mathematical equivalence, while strict FP32 acceptance remains open. Any decision about a different reference backend or precision belongs in a protocol review. M4's original passing evidence remains intact. [D1 archive checksums](../results/week2-closeout-20261213/d1/SHA256SUMS.txt)

## 2. M4 Q1 seed 1 D2

I recalculated argmax for the three retained discrepancies, checked their positions against the frozen validation IDs, and subtracted the three discrepancies from the retained total of 1,453. The original agreement is **1,450/1,453 = 99.7935%**. The absolute Macro-F1 gap is **0.0006803661**, within **0.001**. The original fails its **99.9%** agreement gate. Every case has truth label SITTING. The two codes in each cell are ordered SITTING, STANDING. [Original receipt](../results/week2-qat-production-20261211/production/M4/Q1/seed-1/d2-agreement.json) · [Retained witnesses](../results/week2-closeout-20261213/witness/M4.json)

| Index and frozen sample | Float QAT codes | Integer codes | First conv. code witness | Pool-only predicted class |
|---|---:|---:|---:|---|
| 711 · `subject/21/train/4013` | 38, 38 | 37, 39 | −127 → −126 | STANDING |
| 719 · `subject/21/train/4021` | 40, 39 | 39, 40 | −123 → −122 | SITTING |
| 1320 · `subject/28/train/6492` | 19, 21 | 20, 20 | −112 → −111 | SITTING |

On identical input codes, the first convolution already differs. For index 711, accumulator 348 scales directly to 1.496340 and rounds to 1. Q31 high multiplication gives 192, and right shift by 7 rounds 192/128 to 2. The output zero point −128 gives −127 and −126 respectively. The other witnesses show 5.499776 versus 704/128 and 16.494035 versus 1056/64, with the same one-code effect. Both max pools added zero local errors. Mean pool layer 6 introduced 24, 25 and 30 local differences. It is the first recorded integer-prefix substitution to flip any of these three decisions and flips all three. The output affine introduced zero local differences in the three cases. [Prefix substitutions](../results/week2-closeout-20261213/prefix/M4.json)

**The signed-mean probe clears the numerical gates.** It changes two predictions, leaving sample 719 unresolved. At this cohort size `ceil(0.999 × 1453) = 1452`, so **1,452/1,453 = 99.9312%** passes the agreement threshold. The two flips exchange SITTING and STANDING in opposite directions within the SITTING truth row. Their confusion changes sum to zero, so the Macro-F1 difference remains 0.0006803661. The original failure stands because the probe modifies the float QAT evaluator. It rounds signed input codes over the 32-position pooling window and still uses the float output quantizer. The integer path rounds on the input lattice and then uses separate fixed-point requantization. Earlier convolution differences also survive. The archived full-split intervention tally and the three retained witnesses suffice for this conclusion. I ran no M4 inference. [Intervention code](../scripts/week2_validation_review.py) · [Integer pool](../src/tinyfault/integer/operators.py)

**Correction assessment.** Implementing signed-mean rounding is a defensible candidate for a deployment comparator whose contract specifies that input lattice. The retained evidence supports a semantics comparison, while an implementation defect under the frozen float contract remains unestablished. Check both the mean and output requantization against a pinned independent TFLM reference, exercising negative half ties, zero points and output scales across both profiles. The seed-4 M4 Q1 host parity receipt already shows bit-exact results on 1,000 validation units. That is a different checkpoint from seed 1. Accepting a corrected comparator for D2 is a scientific decision. [Exporter pool contract](../src/tinyfault/tflm/export.py) · [Trained M4 host parity](../results/week2-qat-production-20261211/final-d3/M4/parity.json)

## 3. M3 and M5 quality

I checked all 20 QAT rows across both profiles and verified their backup members and checkpoint identities. The five FP32 references per model come from the original validation-selected Parquets. The table uses sample standard deviations across seeds. Test statistics were recomputed from the archived metrics and once-only QAT ledgers. Q1 allows a mean validation drop of 0.01. Q2 is a reporting baseline with review flagged above a 0.05 drop, so the Q2 cohort means do not trigger it. [Week 1 summary](../results/week1/summary.json) · [M3 summaries](../results/week2-qat-production-20261211/summaries/M3/summary.json) · [M5 summaries](../results/week2-qat-production-20261211/summaries/M5/summary.json)

| Cohort | Validation mean ± SD | Stored test mean ± SD | Validation Δ vs matched FP32 mean | Paired Δ by seed 0–4 |
|---|---:|---:|---:|---|
| M3 FP32 | 0.830460 ± 0.005344 | 0.809476 ± 0.006545 | — | — |
| M3 Q1 | 0.808915 ± 0.005071 | 0.784890 ± 0.002705 | -0.021545 | -0.02019, -0.01450, -0.01074, -0.03246, -0.02982 |
| M3 Q2 | 0.810713 ± 0.044301 | 0.790390 ± 0.047061 | -0.019746 | +0.03032, -0.01885, -0.01680, +0.00160, -0.09499 |
| M5 FP32 | 0.365619 ± 0.024791 | 0.369737 ± 0.023158 | — | — |
| M5 Q1 | 0.351010 ± 0.028154 | 0.374190 ± 0.020245 | -0.014609 | +0.00991, -0.04052, -0.02274, -0.03083, +0.01113 |
| M5 Q2 | 0.346313 ± 0.031951 | 0.359862 ± 0.035816 | -0.019306 | +0.00243, -0.04121, -0.02622, -0.05045, +0.01893 |

### M3 ToyCar

Q1 loses AUC across all five seeds before integer inference. Mean legacy QAT AUC is 0.808876 and integer AUC is 0.808915. That difference is +0.000039, compared with a 0.021545 gap from FP32. Machine 04 has the largest average Q1 loss (−0.033830), followed by 03 (−0.029310). Seed 3 has the worst mean Q1 loss (−0.032464) and worst machine-specific loss (04, −0.054823). Q2 is more seed-dependent. Seed 4 drops 0.094990 on mean AUC, and its machine 01 drops 0.128831. Machine 01 has the largest average Q2 loss (−0.047983). The Q2 seed SD of 0.044301 is much higher than Q1's 0.005071. [FP32 machine AUC records](../results/week2-closeout-20261213/M3.json)

The results point to a QAT-associated change in reconstruction rankings and appreciable Q2 seed variability. The logs show finite per-step losses and recorded epoch metrics. They do not isolate folding, bit width, clipping or optimizer effects. The supplemental deployment path and integer AUC coincide for every checkpoint, so replacing the final evaluator cannot recover the observed Q1 gap. Compare per-machine normal and anomaly reconstruction score distributions, saturation and error contribution by layer using validation clips. A subsequent controlled study could vary clipping or one layer's width at a time, keeping machine weighting, split, checkpoint selection and paired seeds fixed. No classification threshold is part of this AUC task.

### M5 MIT-BIH

Q1 mean legacy QAT macro-F1 is 0.352270 and integer macro-F1 is 0.351010. The integer path adds a 0.001260 mean loss, while the legacy model already trails FP32 by 0.013349. Q1 seed 1 has the worst overall drop (−0.040516), and seeds 0 and 4 improve. The largest average class loss is N (−0.035886). The largest Q1 seed-class loss is N in seed 3 (−0.127974). In that seed, N→S false positives rise from 165 to 2,387 in legacy QAT and 2,396 in integer inference. The shift is already present before converting to the integer evaluator. [Q1 confusion matrices](../results/week2-closeout-20261213/M5.json)

Q2 seed 3 has the worst overall drop (−0.050452). Class V has the largest average Q2 loss (−0.041373) and the largest seed-class loss (seed 1, −0.117333). The validation-only CPU replay reproduced the five Q2 integer metrics and legacy match counts. In seed 1, V F1 moves from 0.515971 (FP32) to 0.447320 (legacy QAT) and 0.398637 (integer). N→V errors grow from 98 to 217 to 267 across those paths. The final integer arithmetic has a measurable secondary effect in this case. [Validation confusion matrices and archived metrics](../results/week2-remaining-issues-investigation/investigation.json)

N/S/V/F/Q validation support is 9,496/6/202/3/2. Q is a predicted class and is excluded from the N/S/V/F macro average. S and F metrics are sensitive to very few positives and many false positives. Check class- and record-level margins, especially N→S and N→V, observer saturation and quantized versus folded FP32 forward behavior. A later paired-seed study could isolate clipping and a predeclared optimization or imbalance treatment using the same split and metric. Evaluate sensitivity to records without retuning on the held-out split. Finite archived losses and mixed seed outcomes support variability and class-specific QAT effects. They give no evidence of an M1-like arithmetic collapse, and do not establish which training component drove the shifts.

## 4. M1 readiness

The v2 and v3 GPU preflight failures occurred before training. Version 4 logged 1,056 steps and saved through epoch 2 at step 704. I checked the saved sampler boundary, checkpoint copies, recorded validation accuracies (9.72%, 10.00%) and missing final test ledger. Step 1,056 is a log boundary. The fresh epoch-3 snapshot did not pass the requantizer's shift bound. The reported failure was shift 56 at `stacks.0.first.0`, channel 1, against maximum 30. The saved checkpoint had already collapsed on the archived validation probe. [Failure log](../results/week2-qat-production-20261211/kaggle-v4/runs/Q1/seed-0/training-process.log) · [Readiness report](week2-m1-d6-readiness-report.md)

Archived CPU evidence shows that SGD updates interact from the first steps. At step 4, updating `stacks.2.first.0` alone moved same-batch loss from 5.0561 to 13.6323. From the epoch-2 saved state, stem scale grew 1.5838 → 507.0193 on the first resumed step, and static certification was lost. At step 745, the raw gradient norm reached 3.7589×10¹². The residual branch gradients sum exactly at their shared input. Large local gains in the folded convolution backward path and an SGD update consistent with its momentum recurrence explain this CPU witness. The first causal CUDA outlier and the initiating mechanism are unresolved. [Same-batch controls](../results/week2-closeout-20261213/early/interventions.json) · [Root-cause evidence](../results/week2-m1-d6-readiness/m1-root-cause.json)

The 48-step norm-10 control improved integer validation accuracy from 12.06% to 63.16% and reached 96.44% agreement. It still missed D2. Applying clipping to the damaged state failed certification, while the fixed EMA control reached only 10% accuracy with zero gradients. This review used those archived control outputs. [Control summaries](../results/week2-m1-d6-readiness/m1-experimental-comparison.json)

Before authorizing M1 production, approve a bounded validation-only diagnostic from verified same-seed FP32 weights on the intended backend. Require telemetry through the first clipping refresh and the epoch-3 risk window, with gradient and momentum norms, observer scales, saturation, parameter changes, layer bounds and batch identities. Require finite values, static int32 certification, no class collapse and credible validation quality and D2 on the unchanged criteria. Then verify the proposed protocol, split and initializer hashes, backend and budget, exact resume, checkpoint and test-ledger policy. Obtain separate production authorization for five fresh Q1 and five fresh Q2 runs. Trained M1 D3 requires parity for the validation median of the completed Q1 cohort on the pinned independent host, including 1,000 ordered validation inputs and exact intermediate codes. [Prior M1 production and D3 plan](week2-final-closeout-report.md#m1-stability-and-recovery)

## Decision table

| Blocker | Implementation correction | Scientific decision | Further execution authorization |
|---|---|---|---|
| D1 strict FP32 folding | No verified correction. Measure a candidate kernel against the same pinned unfused FP32 outputs. | Specify the required backend and fusion semantics before accepting new evidence. | Required for any downstream training rerun or changed baseline. |
| M4 frozen D2 | Candidate for independent verification of deployment pooling and requantization. | Decide whether an independently verified deployment comparator can supply new evidence. Original D2 stays failed. | Required for production or held-out work. |
| M3 and M5 Q1 quality | Evaluator changes alone leave both below the fixed quality gate. | Predeclare paired ablations and diagnostic comparisons for clipping, optimization and class or machine effects. | Required for training diagnostics, amended recipes and production cohorts. |
| M1 stability, ten D5 slots and D3 | Existing safeguards flagged the unstable trajectory. More diagnostic telemetry would help localize the first CUDA divergence. | Approve a bounded diagnostic and review a stability-qualified method. | Required for the diagnostic, ten fresh runs, and the trained parity campaign when eligible. |
| M2 Q2 seed 4 frozen D2 | Deferred open issue. | Owner deferred the original failure at 98.7627%. | Any later experiment requires explicit authorization. |

## Actions requiring further authorization

- Any GPU session, training update or new production experiment, including the bounded M1 diagnostic.
- Any adoption of a changed frozen recipe or evaluation contract, including M3/M5 training ablations and any proposed M4 comparator used for acceptance.
- M1's ten fresh runs and subsequent trained Q1 median parity campaign.
- Any new held-out evaluation or production replacement cohort.

## Verification and preservation

The 46 CPU regression tests cover integer arithmetic and pooling, TFLM export and comparison, frozen configuration, folding and bias/weight quantization fixtures, initializer provenance and reproducibility. The machine-readable receipt includes the test transcript, per-seed values, coefficient and layer witnesses, original and derived metrics, and exact file hashes. All training and held-out metric values used here came from retained records. Git status and the index were checked against the start of the investigation. [Investigation receipt](../results/week2-remaining-issues-investigation/investigation.json)
