# Farag Model 6 on MIT-BIH · independent FP32 reproduction

**PARTIAL REPRODUCTION · 15 December 2026 · MacBook Air M4, CPU**

Across ten frozen checkpoints, DS2 accuracy averaged **92.92%** and macro-F1 **57.17%**. The macro-F1 shortfall was **35.00 percentage points**. The architecture matches the published parameter count. The patient and template safeguards changed the data available for development. The published performance was not reproduced.

[Ten-run CSV](../results/m5-mfcnn-model6-reproduction/per_seed_metrics.csv) · [Aggregate metrics](../results/m5-mfcnn-model6-reproduction/aggregate_metrics.json) · [Final configuration](../results/m5-mfcnn-model6-reproduction/final_config.json) · [Final checkpoints](../results/m5-mfcnn-model6-reproduction/checkpoints/final/) · [SHA-256 manifest](../results/m5-mfcnn-model6-reproduction/SHA256SUMS.txt)

## Results

[Farag (2023), Table 4, Model 6](https://www.mdpi.com/1424-8220/23/3/1365) supplies the reference. Values are percentages, mean ± sample SD across seeds, with DS2 minus published mean in percentage points. Sensitivity means recall. Each macro score is the unweighted arithmetic mean of three class scores. Seeds share the same patients, so the SD quantifies training variability.

| Metric | Published DS2 | Local DS1 validation | Validation min–max | Local DS2 | DS2 min–max | Δ points |
|---|---:|---:|---:|---:|---:|---:|
| Accuracy | 98.18 | 92.25 ± 0.46 | 91.31–92.82 | 92.92 ± 0.60 | 92.25–94.31 | -5.26 |
| Macro precision | 92.44 | 77.41 ± 9.72 | 51.82–84.78 | 56.15 ± 4.34 | 49.07–63.76 | -36.29 |
| Macro sensitivity | 91.90 | 68.38 ± 5.99 | 56.17–75.94 | 63.10 ± 1.70 | 60.32–65.36 | -28.80 |
| Macro F1 | 92.17 | 69.53 ± 6.81 | 53.81–77.50 | 57.17 ± 3.00 | 53.18–62.46 | -35.00 |
| Total parameters | 1,267 | 1,267 | 1,267–1,267 | 1,267 | 1,267–1,267 | 0 |

### All ten final runs

The epoch column gives selected / completed epochs. P, R and F1 denote macro precision, sensitivity and F1. Each row represents 23,322 validation beats and 49,317 DS2 beats. No seed was selected or discarded on DS2.

| Seed | Epoch | Val acc | Val P | Val R | Val F1 | DS2 acc | DS2 P | DS2 R | DS2 F1 | Train s | ms/beat | RSS MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 39 / 59 | 91.31 | 51.82 | 56.17 | 53.81 | 92.54 | 49.07 | 60.32 | 53.18 | 55.8 | 0.216 | 749.2 |
| 43 | 40 / 60 | 91.84 | 84.78 | 64.43 | 67.44 | 92.32 | 51.40 | 60.69 | 53.47 | 50.3 | 0.211 | 738.9 |
| 44 | 102 / 122 | 92.16 | 79.47 | 66.18 | 67.08 | 94.31 | 63.76 | 65.26 | 62.46 | 113.7 | 0.220 | 765.3 |
| 45 | 108 / 128 | 92.64 | 82.57 | 73.32 | 74.98 | 92.59 | 54.44 | 62.68 | 55.25 | 119.3 | 0.217 | 765.6 |
| 46 | 120 / 140 | 92.82 | 83.16 | 75.94 | 77.50 | 92.81 | 55.64 | 63.48 | 57.05 | 126.0 | 0.212 | 792.7 |
| 47 | 156 / 176 | 92.80 | 82.97 | 75.74 | 77.25 | 92.25 | 53.19 | 62.43 | 54.97 | 160.3 | 0.214 | 810.4 |
| 48 | 102 / 122 | 92.06 | 74.20 | 70.80 | 71.20 | 92.87 | 58.85 | 65.36 | 60.45 | 115.6 | 0.216 | 806.6 |
| 49 | 67 / 87 | 92.23 | 82.29 | 64.95 | 67.54 | 93.25 | 58.85 | 62.99 | 58.47 | 82.9 | 0.214 | 818.0 |
| 50 | 113 / 133 | 92.14 | 74.07 | 67.80 | 68.70 | 92.95 | 56.74 | 63.30 | 57.83 | 106.2 | 0.212 | 806.6 |
| 51 | 93 / 113 | 92.48 | 78.71 | 68.52 | 69.79 | 93.31 | 59.59 | 64.46 | 58.53 | 92.9 | 0.220 | 818.0 |

### Class performance

| Class | Measure | Published | Validation | DS2 | DS2 min–max |
|---|---|---:|---:|---:|---:|
| N | Precision | 99.00 | 96.43 ± 0.62 | 98.16 ± 0.58 | 97.11–98.80 |
|  | Recall | 99.10 | 95.80 ± 0.45 | 96.94 ± 0.54 | 96.25–98.16 |
|  | F1 | 99.05 | 96.11 ± 0.14 | 97.54 ± 0.16 | 97.30–97.80 |
| SVEB | Precision | 82.68 | 71.39 ± 27.56 | 14.85 ± 7.24 | 0.00–24.69 |
|  | Recall | 81.60 | 30.15 ± 15.20 | 3.82 ± 2.62 | 0.00–8.98 |
|  | F1 | 82.14 | 41.46 ± 18.52 | 5.94 ± 3.71 | 0.00–12.18 |
| VEB | Precision | 95.63 | 64.39 ± 2.27 | 55.46 ± 7.27 | 48.68–72.03 |
|  | Recall | 95.00 | 79.20 ± 4.40 | 88.53 ± 2.55 | 83.95–92.02 |
|  | F1 | 95.31 | 71.00 ± 2.90 | 68.02 ± 5.83 | 61.85–80.81 |

### Confusion matrices

Rows give truth and columns predictions. Counts sum ten predictions per beat. They represent 23,322 and 49,317 unique beats respectively. [All per-seed matrices](../results/m5-mfcnn-model6-reproduction/confusion_matrices/) · [Record and subclass breakdown](../results/m5-mfcnn-model6-reproduction/confusion_matrices/error_analysis.json)

| Truth | Validation N | Validation SVEB | Validation VEB | DS2 N | DS2 SVEB | DS2 VEB |
|---|---:|---:|---:|---:|---:|---:|
| N | 194,472 | 370 | 8,148 | 429,036 | 3,268 | 10,286 |
| SVEB | 2,490 | 2,011 | 2,169 | 4,441 | 701 | 13,228 |
| VEB | 4,715 | 186 | 18,659 | 3,631 | 62 | 28,517 |

Across the ten evaluations, 17,669 of 18,370 SVEB decisions were missed. Of these, 4,441 went to N and 13,228 to VEB. The largest contributions by count came from records 232 (13,772), 222 (1,875), 202 (545). Record 232 accounts for 1,382 of the 1,837 DS2 SVEB beats, with 48 correct across 13,820 decisions. Even across the other records, SVEB recall was only 14.35%. These calculations describe the frozen results across the entire test set.

## Data and leakage controls

The [MIT-BIH Arrhythmia Database, version 1.0.0](https://physionet.org/content/mitdb/1.0.0/) was already present locally. All 144 header, signal and annotation hashes matched the supplied checksums. The paper's Table 2 partition gave exact raw counts in all five categories, including F and Q (DS1 415 and 8, DS2 388 and 7). The three-class targets omit both.

| Partition | Records | N | SVEB | VEB | Included beats |
|---|---:|---:|---:|---:|---:|
| Published DS1 and local audit | 22 | 45,866 | 944 | 3,788 | 50,598 |
| Excluded 201 within DS1 | 1 | 1,635 | 128 | 198 | 1,961 |
| Local train | 12 | 23,932 | 149 | 1,234 | 25,315 |
| Local validation | 9 | 20,299 | 667 | 2,356 | 23,322 |
| Published and local DS2 | 22 | 44,259 | 1,837 | 3,221 | 49,317 |

| Partition | Record IDs |
|---|---|
| train | 101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124 |
| validation | 203, 205, 207, 208, 209, 215, 220, 223, 230 |
| test | 100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234 |
| Paced exclusions | 102, 104, 107, 217 |

**Patient overlap.** [PhysioNet's database directory](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm) identifies 201 and 202 as the same patient. The local header of 202 also records the shared tape. Removing 201 from DS1 validation preserves the entire published test set and leaves 43 distinct subjects. All DS1 training records are below 200. No beat-level split was used. [Dataset audit](../results/m5-mfcnn-model6-reproduction/dataset_audit.json) · [Split manifest](../results/m5-mfcnn-model6-reproduction/split_manifest.json)

| Stage | Implementation |
|---|---|
| Annotation mapping | N ← N, L, R, e, j. SVEB ← A, a, J, S. VEB ← V, E. Exclude F, /, f, Q from targets. Non-beat events do not define RR intervals. |
| Signal | Physical MLII from the header, second channel for 114. Resample the full 360 Hz signal to 128 Hz by polyphase 16/45. No additional band-pass, z-scoring or denoising. |
| Alignment | Round the scaled annotation to nearest, use offsets −32…+31, replicate boundary samples as needed. Train/validation/DS2 had 6/4/14 padded beats. |
| Input | Backward first difference within each 64-sample window, first difference zero. Input shape 64 × 1. |
| RR clock | Original annotation times, all AAMI beat symbols including F and Q before filtering targets. Trailing means include the current pre-RR and exclude post-RR. Use up to 80 and 400 intervals, reset each record. |
| Four features | Pre/local, post/local, pre/global, post/global. Missing history or unavailable intervals use the neutral ratio 1. Post-RR requires observing the next beat. |
| Independent checks | Reconstructed beat IDs, labels, centers, differences, padding and RR from raw data. Recomputed template means and checked restored logits, scores and schedules. [DS1 checks](../results/m5-mfcnn-model6-reproduction/data_verification.json) · [DS2 audit](../results/m5-mfcnn-model6-reproduction/ds2/input_verification.json) |

The [third-party implementation](https://github.com/octavianmm/ecg-arrhythmia-tflite-repro/blob/503c313afae366f2d027f05a748b49c49df594b5/mfcnn_repro.py) informed resampling, rounding, derivative alignment, feature order and callback defaults. It omits record endpoints, pads incomplete windows with zeros and uses the full DS1 template mask. Here endpoints are retained to match Table 2, the signal edge is replicated, and only training beats can initialize filters. The paper does not fully specify RR endpoints, callback choices or numerical resampling. Its timing discussion mentions normalization without a waveform formula. We followed its raw-signal description in §3.

## Architecture and matched filters

| Operation | Output per beat | Parameters |
|---|---|---:|
| Trainable Conv1D, 11 filters × 32, stride 1, SAME, zero biases initially | 64 × 11 | 363 |
| Batch normalization, tanh, global temporal maximum | 11 | 44 |
| Four RR scalars, shared Dense ReLU 32 → 16 → 8 | 4 × 8 | 64 + 528 + 136 |
| Flatten RR, concatenate ECG, Dense softmax | 32 → 43 → 3 | 132 |
| Total | 1,245 trainable + 22 BN state | **1,267** |

Each kernel uses the center 32 samples (indices 16–47) of a mean derivative. Keras cross-correlation uses the template in forward order. The three-class model removes F and Q from the general 13-template scheme. Seven of the eleven requested symbols occur below record 200. For the other four, the only supplied signal is the corresponding training super-class mean, a documented approximation related to the alternative in §5.2. No validation or DS2 beat contributes. The eleven trainable slots start with nine distinct waveforms of rank seven. The two SVEB proxies coincide, as do the V and E filters. None was randomly initialized.

| Slot symbol | Parent | Subclass training beats | Initialization | Beats averaged |
|---|---|---:|---|---:|
| N | N | 17,737 | N | 17,737 |
| L | N | 2,492 | L | 2,492 |
| R | N | 3,697 | R | 3,697 |
| e | N | 0 | N parent mean (proxy) | 23,932 |
| j | N | 6 | j | 6 |
| A | SVEB | 118 | A | 118 |
| a | SVEB | 0 | SVEB parent mean (proxy) | 149 |
| J | SVEB | 31 | J | 31 |
| S | SVEB | 0 | SVEB parent mean (proxy) | 149 |
| V | VEB | 1,234 | V | 1,234 |
| E | VEB | 0 | VEB parent mean (proxy) | 1,234 |

[Keras summary](../results/m5-mfcnn-model6-reproduction/model_summary.txt) · [Architecture](../results/m5-mfcnn-model6-reproduction/model_architecture.json) · [Template audit](../results/m5-mfcnn-model6-reproduction/template_audit.json) · [Preprocessing](../results/m5-mfcnn-model6-reproduction/preprocessing_audit.json)

## DS1 development and selection

All runs used FP32 TensorFlow 2.20.0 and Keras 3.13.1 on Python 3.12.12, Adam at 0.001, one-hot categorical cross-entropy, batch 512 including the final partial batch, and up to 500 epochs. Each seed resets initialization and shuffling. There was no class weighting, resampling of classes, threshold tuning or focal loss. Both callback variants halve the rate after six plateau epochs (minimum improvement 0.0001, floor 1e-6) and stop after 20 epochs without improvement, restoring the earliest best checkpoint. Farag §5.3 specifies an adaptive rate and early stopping but leaves these settings open.

| DS1 callback monitor | Accuracy % | Macro P % | Macro R % | Macro F1 % | SVEB recall % |
|---|---:|---:|---:|---:|---:|
| Minimize cross-entropy | 88.99 | 55.92 | 42.01 | 43.71 | 0.01 |
| Maximize macro-F1 | 92.25 | 77.41 | 68.38 | 69.53 | 30.15 |

The loss-based run selected epochs 6–15. In 9/10 seeds, no SVEB beat was correctly detected in validation. Record 207 contains a 100.02-second interval between mapped beats spanning ventricular flutter annotations. Its two extreme examples contributed 4.4–13.6% of the loss at the selected checkpoints. The inputs were retained. This concentration motivated testing a different callback monitor, with the training objective unchanged.

Before that comparison, a [DS1-only decision rule](../results/m5-mfcnn-model6-reproduction/validation_monitor/plan.json) required paired improvements in both initial seeds' macro-F1 and higher mean recall for SVEB and accuracy. The pilot passed, so the same monitor was tested for the remaining eight seeds. The final choice required better ten-seed means on all three measures. **validation macro-F1** selected the whole cohort. The paired development runs share seed initializations. Only ten final checkpoints went to DS2. [Paired comparisons](../results/m5-mfcnn-model6-reproduction/development_review.json) · [Epoch log](../results/m5-mfcnn-model6-reproduction/training_log.csv) · [Evaluation lock](../results/m5-mfcnn-model6-reproduction/evaluation_freeze.json) · [Completion receipts](../results/m5-mfcnn-model6-reproduction/ds2/complete.json)

### Local execution

| Measurement across final seeds | Mean | SD | Min | Max |
|---|---:|---:|---:|---:|
| Epochs | 114.0 | 36.3 | 59.0 | 176.0 |
| Selected epoch | 94.0 | 36.3 | 39.0 | 156.0 |
| Training (s) | 102.31 | 33.10 | 50.33 | 160.33 |
| Mean single-beat latency (ms) | 0.2153 | 0.0033 | 0.2106 | 0.2204 |
| Median latency (ms) | 0.2118 | 0.0025 | 0.2090 | 0.2162 |
| p95 latency (ms) | 0.2400 | 0.0119 | 0.2233 | 0.2572 |
| Training process high-water RSS (MiB) | 787.1 | 29.7 | 738.9 | 818.0 |
| Evaluation process high-water RSS (MiB) | 662.5 | 1.9 | 658.9 | 664.7 |
| DS2 batched inference (s) | 0.264 | 0.005 | 0.255 | 0.275 |

Training time runs from callback initialization through the last epoch, including validation and best-weight writes. Training workers overlapped, so the 1023.1 summed seconds are worker time. High-water memory is per process and can carry over from earlier seeds in that worker. CPU operations used two intra-op threads, one inter-op thread and one private input thread. The warmed batch-one measurement uses 20 warm-ups and 200 calls per seed on DS1 validation tensors with synchronous NumPy readback. It excludes preprocessing, RR acquisition and tracing. DS2 timing includes tracing and batch inference. No Metal or external GPU was used.

### Verification and interpretation

The first smoke attempt stalled with WFDB imported before TensorFlow. Reversing import order allowed the [50-update smoke test](../results/m5-mfcnn-model6-reproduction/smoke.json) to complete. A post-training probability-clipping check on seeds 42 and 43 understated extreme cross-entropy losses. Rechecking those same checkpoints from pre-softmax logits with stable log-sum-exp agreed with Keras. All restored validation probabilities matched bitwise. Independent NumPy forward calculations covered 512 validation examples per checkpoint, and scikit-learn checked per-class and macro metrics. All eight CPU tests passed after correcting the endpoint test to account for excluded labels that still participate in RR. [Loss cohort verification](../results/m5-mfcnn-model6-reproduction/run_verification.json) · [Macro cohort verification](../results/m5-mfcnn-model6-reproduction/validation_monitor/run_verification.json) · [Tests](../results/m5-mfcnn-model6-reproduction/unit_tests_verified.log)

The training split contains 149 SVEB beats out of 25,315 (0.59%). Records 118 and 124 contribute 127 of those 149. The three-class DS2 SVEB prevalence is 3.72%. The scarcity of training morphologies, patient shift, template substitutions and unknown callback details limit attribution. The paper's mention of over 50,000 training examples is consistent with the whole DS1 count, while the explicit record cutoff leaves only 25,315 for gradient updates. No inference about the authors' actual code follows from that discrepancy.

The [original Week 1 M5](../docs/week1-results.md) used 256-sample filtered, standardized beats, a different validation partition and five outputs. It averaged 36.56% validation and 36.97% test macro-F1 over N/S/V/F with all five predictions counted. This experiment's three-class score cannot establish a controlled improvement over M5 or close any Week 2 requirement. Existing M5 checkpoints, configuration, baseline and D1–D7 evidence remain separate.

[Reproduction commands](../results/m5-mfcnn-model6-reproduction/README.md) · [Training settings for the loss monitor](../results/m5-mfcnn-model6-reproduction/config.json) · [Test-evaluated checkpoints and settings](../results/m5-mfcnn-model6-reproduction/evaluation_freeze.json)
