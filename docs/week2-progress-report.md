# Week 2 progress report

December 13–14, 2026 evidence review. **Week 2 remains open.** See the [consolidated decision, validation diagnostics and conditional execution commands](week2-final-closeout-report.md).

## Executive summary

Week 2 built the quantization-aware training (QAT), integer inference, TFLite Micro (TFLM), and fault-injection infrastructure needed for Week 3. The audit verified **39 of 50 completed QAT runs** from their original Parquet records and archive hashes. **38 of those 39** meet the frozen D2 validation criteria on the verified evaluation paths. Trained median-Q1 TFLM parity is documented for **four of five models**. D6, the M2 Q1 validation-only fault pilot, finalized **60 of 60 trials** and was independently reconciled from the SHA-256-verified Mac archive. [Seed records and audit evidence](week2-progress-evidence.json)

Week 2 remains open. M1 training instability, the unstarted M2 Q2 seed 4, M4 Q1 seed 1's D2 agreement gap, and the M3 and M5 Q1 quality gaps affect Week 3 scheduling. M1's trained D3 comparison also remains open. [Week 1 reference results](week1-results.md)

## Experimental infrastructure

- **D1 and production QAT.** Training starts from the same-seed Week 1 best checkpoint. BatchNorm is folded before QAT. The module uses per-output-channel symmetric weights at 2, 4, or 8 bits, per-tensor asymmetric activations at 4 or 8 bits, and symmetric A16 fake quantization. It uses a straight-through estimator, a 100-candidate MSE weight-clipping search per channel, and activation EMA decay of 0.99 per training batch. Folded FP32 biases stay fixed and their integer codes are recomputed from current scales. The independent FP64 formula matched all 170 affine/BatchNorm pairs. Real inputs exceed the unchanged FP32 absolute tolerance of `1e-5` for M1, M2, M3 and M5. M4 met it on its real probe. The new comparison used all 4,445 retained validation feature tensors per M2 seed. All five seeds exceeded the limit, reaching a maximum of 3.0517578125e-5. [D1 technical report](week2-d1-technical-report.md)
- **D2 and D3 deployment.** The simulator implements checked int32 accumulation and bias addition, fixed-point per-channel requantization, and storage-domain clamps. Static bounds certify clean execution. Explicitly enabled diagnostic paths can check uncertified arithmetic at runtime and reject an out-of-range operation. A16 support remains conditional on per-layer and per-channel range certification. The host TFLM reference build pins commit `330b1747c9d51c0e394f51a2a34ff42deb9b95f5` and uses the reference int8 kernels with `TFLITE_SINGLE_ROUNDING=0`. It compares input, intermediate and final codes and prepared multipliers and shifts. Trained parity is for Q1. Q2 remains a simulator profile. [Integer operators](../src/tinyfault/integer/operators.py) · [D3 method and reference build](week2-d3-technical-report.md)
- **D4 fault library.** FM1, FM2, FM2b, FM3, FM4, and FM5 operate at recorded storage boundaries. Transient masks are keyed to the exact input identity and persistent masks to the trial. SHA-256 and NumPy 2.3.4 PCG64 bind trial, sample, and tensor identities independently of batching and traversal. Activation injection occurs after requantization and clamping and before downstream consumers. The version-1 tests cover zero-fault identity, BER, stuck-at behavior, Poisson burst calibration, deterministic replay, restoration, and the single-weight accumulator shortcut. The fixed-bit filter applies where supported and is excluded for FM2b to preserve the burst distribution. These are unit-level results. D6 exercised FM2 and FM3 on M2. [D4 technical report](week2-d4-technical-report.md)
- **Automation and provenance.** The campaign runner verifies recovery boundaries, preserves observer and clipping state, and selects the earliest checkpoint at the best integer validation score. A durable ledger binds the original test evaluation to that checkpoint. Parquet records preserve the run configuration, dataset fingerprints, train time, runtime identity, source SHA-256, Git SHA, and selected epoch. The production source digest carries the experimental code identity alongside the shared Git HEAD. Seed exports are independently verifiable. D6 uses a transactional SQLite ledger and separate archive receipts. [QAT lifecycle](week2-qat-production-pipeline.md) · [Campaign and aggregation scripts](../scripts/qat_campaign.py) · [Aggregation entry point](../scripts/qat_campaign_summary.py)

## Five-model progress

Q1 is W8/A8 and Q2 is W4/A8. The two profiles share the model's frozen QAT recipe. Each cell reports complete runs out of the five planned seeds. All 25 Week 1 FP32 reference runs remain the baseline. [Week 1 architecture, data and metrics](week1-results.md) · [Dataset and split documentation](dataset-documentation.md)

| Model and dataset | Validation metric | Frozen QAT recipe | Q1 trained | Q2 trained | Current deployment status |
| --- | --- | --- | ---: | ---: | --- |
| M1 ResNet8, CIFAR-10 | Top-1 accuracy | SGD, momentum 0.9, LR 0.01 cosine, 30 epochs, batch 128 | 0/5 | 0/5 | Q1 seed 0 interrupted in epoch 3. Preliminary TFLM parity is available. The trained comparison awaits a completed Q1 cohort. |
| M2 DS-CNN, Speech Commands v0.02 | Top-1 accuracy | Adam, LR 0.0001 constant, 10 epochs, batch 100 | 5/5 | 4/5 | All nine trained seeds meet D2 after the evaluation correction. Q1 seed 1 is the trained D3 median and the D6 checkpoint. Q2 seed 4 was never launched. |
| M3 fully connected autoencoder, ToyADMOS ToyCar | Mean per-machine ROC-AUC | Adam, LR 0.0001 constant, 20 epochs, batch 512 | 5/5 | 5/5 | Both profiles meet D2. Trained Q1 TFLM parity is verified. Q1's mean AUC requires recipe review under the Week 2 criterion. |
| M4 1D CNN, UCI HAR | Six-class macro-F1 | Adam, LR 0.0001 constant, 20 epochs, batch 64 | 5/5 | 5/5 | Trained Q1 median passes D3. Q1 seed 1 remains below the frozen D2 prediction-agreement threshold. |
| M5 1D CNN, MIT-BIH Arrhythmia | N/S/V/F macro-F1 | Adam, LR 0.0001 constant, 15 epochs, batch 256 | 5/5 | 5/5 | Both profiles meet D2. Trained Q1 TFLM parity is verified. Q1's mean macro-F1 requires recipe review under the Week 2 criterion. |

M2's completed QAT runs used the pinned Tesla T4 environment. M3–M5 used the recorded Apple Silicon CPU environment for QAT. This is separate from the Week 1 backend choices. M1's interrupted CUDA run and its isolated CPU diagnostic runs contribute no completed QAT seed. [Per-seed provenance](week2-progress-evidence.json) · [M1 and M2 investigation](week2-m1-m2-resolution-report.md)

## D2–D5 results

### D2 validation corrections

Of 39 archived original floating QAT comparisons, **9 passed**. All nine are M4 runs. The reviewed total of **38** includes 29 supplemental M2, M3 and M5 comparisons using deployment-aware evaluation. These reuse integer operations, so they check consistency and cannot independently certify the original floating path. The evidence now distinguishes the original receipt from the prior matrix label for every seed.

The frozen classification comparison requires at least 99.9% identical predictions and no more than 0.001 absolute metric difference. For M3, at least 99.9% of windows must agree within one code at every reconstruction coordinate. The absolute mean AUC difference must be at most 0.001. Anomaly–normal score comparisons, including ties, must reach at least 99.9% agreement averaged equally across the four machine IDs. The original clip-level reconstruction-error aggregation is retained. [D2 implementation](../src/tinyfault/integer/validation.py) · [Per-seed D2 evidence](week2-progress-evidence.json)

- M3 and M5 revalidation used preserved trained checkpoints and a deployment-compatible evaluation forward. D2 applies the integer affine storage boundary and, for M5, rounds signed global-pooling means in the input-code domain. The original floating-point gradient path remains available through the STE. M3 reproduced 100% reconstruction and ranking agreement on 1,231 clips and 418,540 windows per seed, with zero AUC difference. All ten M5 seeds reproduced 100% prediction agreement and zero macro-F1 difference on 9,709 beats per seed.
- M2's separate evaluation-forward correction reproduced 4,445 of 4,445 validation predictions and zero accuracy difference for each of the nine archived checkpoints. The derived evidence preserves both the original and the corrected record. M4 Q2 controls reproduced their original results. M4 Q1 seed 1 matched 1,450 of 1,453 predictions, with an absolute macro-F1 difference of 0.0006803661. Its metric difference meets the tolerance and its prediction agreement is below 99.9%. No new held-out evaluation was used to establish these results. [M2 correction and M4 comparison](week2-m1-m2-resolution-report.md)

### D3 trained checkpoint parity

The table uses the validation median of each completed Q1 cohort. It records exact agreement of all checked codes and fixed-point parameters. Preliminary M1 parity used 1,000 real validation images with a diagnostic state that had zero optimizer updates. [D3 protocol](week2-d3-technical-report.md) · [Trained parity receipts](week2-progress-evidence.json)

| Model | Trained median seed / epoch | Validation units | Invocations | Prepared parameter frames | Bit-exact result |
| --- | --- | --- | --- | --- | --- |
| M1 | — | — | — | — | Trained checkpoint pending |
| M2 | 1 / 10 | 1,000 examples | 1,000 | 11 | Identical |
| M3 | 0 / 20 | 1,000 clips | 340,000 | 10 | Identical |
| M4 | 4 / 1 | 1,000 examples | 1,000 | 8 | Identical |
| M5 | 4 / 9 | 1,000 examples | 1,000 | 10 | Identical |

M2 also matched the other 3,445 validation inputs with its trained seed-1 export. Across the two M2 invocations, 66,675 input, intermediate, and output tensor frames and 22 prepared parameter frames matched. [M2 trained parity details](week2-m1-m2-resolution-report.md#m2-validation-trained-parity-and-integration)

### D5 production metrics

The completed quality review found lower M3 AUC on all five seeds, with the largest mean losses on machines 04 and 03. M5 macro-F1 declined on three seeds and improved on two. The largest mean class decline was for N. Both five-seed means still miss the Q1 gate. M4’s three changes involve sitting and standing. Integer-prefix replay first changes those decisions at global average pooling, and signed mean rounding alone explains two of them. [Detailed measurements](week2-final-closeout-report.md)

The newest local 50-slot matrix was checked against the original per-seed Parquet records and their backup hashes. The table was recomputed from those records. Each mean includes every completed seed in the cohort, including M4 Q1 seed 1. Sample SD uses `ddof=1`. The held-out column uses the original committed test metrics. The validation delta is QAT mean minus the corresponding Week 1 FP32 mean on the 0–1 scale. M2 Q2 is a four-seed partial cohort. [All 50 planned slots, source hashes and metrics](week2-progress-evidence.json)

| Model | Profile | Trained | D2 verified | FP32 validation mean | Validation mean ± sample SD | Test mean ± sample SD | Δ validation vs FP32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 | Q1 | 0/5 | — | 0.894560 | — | — | — |
| M1 | Q2 | 0/5 | — | 0.894560 | — | — | — |
| M2 | Q1 | 5/5 | 5/5 | 0.933948 | 0.933228 ± 0.001671 | 0.923599 ± 0.006516 | -0.000720 |
| M2 | Q2 | 4/5 | 4/4 | 0.933948 | 0.915523 ± 0.007755 | 0.902147 ± 0.010656 | -0.018425 |
| M3 | Q1 | 5/5 | 5/5 | 0.830460 | 0.808915 ± 0.005071 | 0.784890 ± 0.002705 | -0.021545 |
| M3 | Q2 | 5/5 | 5/5 | 0.830460 | 0.810713 ± 0.044301 | 0.790390 ± 0.047061 | -0.019746 |
| M4 | Q1 | 5/5 | 4/5 | 0.966584 | 0.963088 ± 0.014899 | 0.933908 ± 0.004304 | -0.003496 |
| M4 | Q2 | 5/5 | 5/5 | 0.966584 | 0.965363 ± 0.006684 | 0.930714 ± 0.003451 | -0.001220 |
| M5 | Q1 | 5/5 | 5/5 | 0.365619 | 0.351010 ± 0.028154 | 0.374190 ± 0.020245 | -0.014609 |
| M5 | Q2 | 5/5 | 5/5 | 0.365619 | 0.346313 ± 0.031951 | 0.359862 ± 0.035816 | -0.019306 |

The Week 2 Q1 limit is a drop of 0.01 in the validation metric. M2 and M4 are within that limit on their five-seed means, with M4's separate D2 discrepancy still open. M3 and M5 drop by 0.021545 and 0.014609 respectively. M1 has no completed Q1 cohort for comparison. Q2 is a measured baseline under the original plan. [Week 1 metrics](../results/week1/summary.json) · [D5 seed and cohort evidence](week2-progress-evidence.json)

The M1 CUDA run reached a requantization ratio requiring left shift 56, outside the checked limit of 30, during epoch-3 validation. Bounded replay reproduced large gradients, optimizer-driven weight growth and loss of int32 certification. The evidence does not establish the first cause of the original CUDA trajectory. Isolated gradient clipping and observer-freeze controls did not establish a production-ready recipe. M2 Q2 seed 4 requires a fresh run from the verified FP32 seed-4 initializer after separate authorization. [M1 replay and controls](week2-m1-d6-readiness-report.md) · [M2 time limit and readiness](week2-m1-m2-resolution-report.md#m2-q2-seed-4)

## D6 scientific results

The pilot used the trained M2 Q1 validation-median checkpoint, seed 1 at epoch 10. Kaggle ran the frozen CPU configuration using Python 3.12.12, PyTorch 2.10.0+cpu, NumPy 2.3.4 and one PyTorch intra-op thread. The raw-input preflight matched all 4,077 required paths and hashes. The campaign scheduled 4,445 validation identities per trial, 45 batches per trial at batch size 100, and ten trials per condition across six conditions. FM2 flips stored activation bits independently for each sample. FM3 holds flips on stored weights, biases and requantization parameters fixed within a trial. The tested BERs were `0.00001`, `0.0001`, and `0.001`. [Approved identity and accounting](week2-d6-methodology-approval.md) · [Archive and input receipts](week2-progress-evidence.json)

The independently retained ledger reconciles **60 finalized trials, 2,700 committed batches, and 266,700 planned sample observations**. Zero sample identities remain unresolved. The ledger contains **182,245 committed predictions** and **84,455 unavailable dispositions**. The unavailable outcomes comprise 855 sample-attributed checked rejections and 83,600 other observations from the affected batches. Unavailable outcomes contribute to the operational denominator. Incorrect outcomes have a committed prediction whose class disagrees with the target. [All 60 trial rows and ledger totals](week2-progress-evidence.json)

| Mode / BER | Available predictions | Incorrect | Unavailable | Availability | Trial mean ± sample SD (n) | Pooled conditional | Available and correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FM2 / 0.00001 | 44,450 | 3,125 | 0 | 100.00% | 0.929696 ± 0.000729 (10) | 0.929696 | 0.929696 |
| FM2 / 0.0001 | 44,450 | 4,945 | 0 | 100.00% | 0.888751 ± 0.002426 (10) | 0.888751 | 0.888751 |
| FM2 / 0.001 | 44,450 | 25,380 | 0 | 100.00% | 0.429021 ± 0.005584 (10) | 0.429021 | 0.429021 |
| FM3 / 0.00001 | 40,005 | 6,477 | 4,445 | 90.00% | 0.838095 ± 0.282818 (9) | 0.838095 | 0.754286 |
| FM3 / 0.0001 | 8,890 | 4,260 | 35,560 | 20.00% | 0.520810 ± 0.562822 (2) | 0.520810 | 0.104162 |
| FM3 / 0.001 | 0 | 0 | 44,450 | 0.00% | — (0) | — | 0.000000 |

Availability divides committed predictions by 44,450 scheduled observations. Conditional accuracy uses only committed predictions. The reported trial mean and sample SD give equal weight to each defined trial accuracy, with the contributing count shown as `n`. Pooled accuracy combines the prediction counts first. Available and correct divides correct committed predictions by all 44,450 scheduled observations. Undefined quantities remain null in the evidence. [Revision 3 formulas](week2-d6-methodology-final-review.md#statistical-formulas)

| FM3 BER | Trials with rejection / nonempty-mask trials | Sample-attributed trials | Batch-scoped trials | Rejection rate |
| --- | ---: | ---: | ---: | ---: |
| 0.00001 | 1/8 | 1 | 0 | 12.5% |
| 0.0001 | 8/10 | 8 | 0 | 80.0% |
| 0.001 | 10/10 | 10 | 0 | 100.0% |

The FM3 rejection endpoint counts a scheduled nonempty-mask trial once when any attempt contains durable checked-arithmetic rejection evidence. All observed checked rejections were sample-attributed. The lowest FM3 BER had two empty-mask trials, which remain in the accuracy and availability measures. At the highest FM3 BER, all ten nonempty-mask trials had durable rejections and no predictions were committed. Conditional accuracy is undefined and the available-and-correct rate is zero. A checked rejection establishes an arithmetic guard event without assigning detection or causality to an individual flipped bit.

All **28,455,983** planned injection identities had verified application evidence. The ledger records **28,568,095** applications across attempts, including repeated uses of persistent masks. Zero distinct production batch identities were interrupted and zero were recovered, so the production recovery rate is undefined. Separate synthetic recovery fixtures test the restart path. The resumable archive transfer was a retention operation. [Ledger and fault-record receipts](week2-progress-evidence.json)

FM2 accuracy declined across the three observed BERs. For FM3, conditional accuracy applies to a shrinking set of available predictions as rejection increases. The clean validation reference was **0.93295838**. These measurements describe one checkpoint and one validation split. Generalization to other models, seeds, or devices remains unmeasured by this pilot. [Clean baseline and per-trial results](week2-progress-evidence.json)

### Runtime and throughput

| Mode / BER | Timed batch execution (s) | Scheduled observations per timed second | Committed predictions per timed second |
| --- | ---: | ---: | ---: |
| FM2 / 0.00001 | 1659.99 | 26.78 | 26.78 |
| FM2 / 0.0001 | 1706.36 | 26.05 | 26.05 |
| FM2 / 0.001 | 3659.61 | 12.15 | 12.15 |
| FM3 / 0.00001 | 1062.93 | 41.82 | 37.64 |
| FM3 / 0.0001 | 811.93 | 54.75 | 10.95 |
| FM3 / 0.001 | 602.09 | 73.83 | 0.00 |

The timing sums the per-batch faulted execution interval in the sealed trial records. It includes checked failures that can exit early, and excludes the FM2 mask-planning pass before the timer, final batch commit, and archive export. Higher attempted-batch sample rates in FM3 can coexist with fewer produced predictions. End-to-end runner time through archive sealing was **4h 52m 18s**. The last timestamped Kaggle console event was at **5h 21m 29s** from session start. D6 consumed **zero GPU hours**. The nine completed M2 QAT records sum to **3.39 engine hours in GPU-configured runs**, including CPU work inside those runs. A complete Week 2 billed GPU-hour total is unavailable from the retained receipts. [Runtime and throughput evidence](week2-progress-evidence.json)

The D6 timings size a comparable CPU run. A defensible Week 3 GPU-hours estimate still needs the actual workload and measured throughput for the intended backend, including preprocessing, persistent-mask handling, rejection accounting, and trace writes. Retain the successful-prediction rate alongside the attempted rate when planning resource use.

## Evidence and reproducibility

The [compact evidence file](week2-progress-evidence.json) records the dated plan fingerprint, all 50 D5 slots, the 39 source Parquet hashes and corresponding backup hashes, the four trained D3 receipts, and all 60 D6 trial rows with archive and ledger receipts. The file contains text metadata, measurements, and SHA-256 digests. In a checkout with the private evidence restored, verify the referenced SHA-256 values before rerunning table aggregation. The original release evidence remains separate from derived audit files.

| Evidence | Repository-relative location and use |
| --- | --- |
| Week 1 FP32 baselines | [Summary JSON](../results/week1/summary.json) and [publication checksums](../results/week1/SHA256SUMS.txt) |
| Latest D5 run matrix and original seed results | Local `results/week2-m1-d6-readiness/updated-50-run-matrix.json`. The compact file lists the source Parquet path and hash per completed seed. |
| D2 correction and D3 receipts | Local `results/week2-m1-m2-resolution/m2-shared-regression/`, `results/week2-m1-m2-resolution/m2-trained-tflm/`, and `results/week2-qat-production-20261211/final-d3/`. |
| D6 terminal status and statistics | Local `results/week2-d6-production-20261213/direct-retention/final-scientific-report.md`, `d6-execution/terminal.json`, and `d6-execution/trial-report.json` beneath the same retention directory. |
| D6 independent ledger audit and logs | Local `results/week2-d6-production-20261213/direct-retention/independent-reconciliation.json`, `ledger-core-cross-check.json`, `fault-record-cross-check.json`, and `execution-evidence.tar.gz.sha256`. |
| D6 retained original | Local `results/week2-d6-production-20261213/direct-retention/local-backup/campaign.tar.gz` and the adjacent SHA-256 receipt. The **4,778,027,959-byte** archive and all seven members matched their receipts in this documentation audit. |

The large campaign archive and the local execution evidence remain outside Git. The earlier documentation audit checked the archive and each member, then reconciled the sealed trial counts and timings against the direct Mac ledger audit. This closeout used compact D6 receipts, archive size and prior member digests only. It also checked the original D5 test ledger identities and metrics against the Parquet records. [Compact audit evidence and exact digests](week2-progress-evidence.json)

## Remaining work and Week 3 handoff

The [closeout report](week2-final-closeout-report.md) contains the D7 briefing, remaining authorization decisions, all 50 slot dispositions and the verification commands. No new GPU work or held-out evaluation occurred. The current CPU suite passed all 212 tests, with 52 targeted repeats and three additional M1 control tests. No production source, mask, recipe or threshold changed.

| Deliverable | Status | Remaining scope |
| --- | --- | --- |
| D1 | INCOMPLETE | Address four real FP32 folding failures. Keep A16 execution conditional on safe bounds. |
| D2 | INCOMPLETE | M4 Q1 seed 1 fails agreement. M1 and M2 Q2 seed 4 lack final proofs. Distinguish shared arithmetic from independent checks. |
| D3 | BLOCKED | Four trained cohorts pass. M1 requires all five compatible Q1 results before median selection. |
| D4 | COMPLETED | All seven v1 unit criteria pass. FM2b preserves burst lengths by excluding the fixed-bit filter. |
| D5 | INCOMPLETE | 39/50. M1 remains unstable, M2 Q2 seed 4 awaits authorization. M3/M5 reviews are complete and their quality gates still fail. |
| D6 | COMPLETED | Approved pilot and independent preservation verified. A numeric Week 3 GPU budget still needs workload and backend timing. |
| D7 | COMPLETED | Briefing delivered with recorded durations. Exact historical GPU billing is unavailable. |

Keep M1 and M3–M5 campaigns on hold. M2 Q1 has the strongest evidence for planning, subject to the folding and D2 interpretation decisions and separate campaign authorization.
