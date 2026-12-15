# Farag Model 6 follow-up on MIT-BIH

**PARTIAL REPRODUCTION**

Follow-up DS2 accuracy averaged **92.90%** and macro-F1 **58.54%** across ten frozen checkpoints. The local architecture has **1,267 parameters** and the full-DS1 initializer contains eleven observed subclass means. The published 92.17% macro-F1 is still the reference result. [Frozen metrics and run receipts](../results/m5-mfcnn-model6-reproduction/final-metrics.json)

| Metric | Farag DS2 % | Previous DS2 % | Paper-protocol DS1 % | Follow-up DS2 % | Follow-up minus Farag, pp |
|---|---:|---:|---:|---:|---:|
| Accuracy | 98.18 | 92.92 | 91.10 ± 0.45 | 92.90 ± 0.37 | -5.28 |
| Macro precision | 92.44 | 56.15 | 75.76 ± 4.71 | 57.48 ± 2.49 | -34.96 |
| Macro sensitivity | 91.90 | 63.10 | 67.15 ± 6.04 | 63.76 ± 2.10 | -28.14 |
| Macro-F1 | 92.17 | 57.17 | 67.77 ± 6.43 | 58.54 ± 2.22 | -33.63 |
| SVEB precision | 82.68 | 14.85 | 71.85 ± 13.41 | 17.39 ± 7.91 | -65.29 |
| SVEB recall | 81.60 | 3.82 | 30.10 ± 13.38 | 6.43 ± 4.07 | -75.17 |
| SVEB F1 | 82.14 | 5.94 | 41.21 ± 17.20 | 9.24 ± 5.34 | -72.90 |
| N recall | 99.10 | 96.94 | 95.03 ± 0.89 | 96.84 ± 0.67 | -2.26 |
| VEB recall | 95.00 | 88.53 | 76.32 ± 6.61 | 88.00 ± 3.68 | -7.00 |

Local values with ± show sample SD across ten seeds. Per-seed scores, minimum and maximum, and metric definitions are in the [comparison CSV](../results/m5-mfcnn-model6-reproduction/paper-vs-local.csv) and [metrics JSON](../results/m5-mfcnn-model6-reproduction/final-metrics.json). Published values are from Model 6, Table 4. [Farag 2023](https://www.mdpi.com/1424-8220/23/3/1365)

## What the sources establish

The §5.2 template description uses DS1 and the Figure 4 panels include e, a, S and E. None occurs in the below-200 gradient-training partition. A full-DS1 template pass is therefore the strongest reading of the paper. All eleven panels use observed subclasses. The third-party code confirms a full DS1 mask and crops 16 samples from each side. The authors’ actual training code, callback settings and exact preprocessing formulas remain unavailable. [Paper §§3, 5.2 and 5.3](https://www.mdpi.com/1424-8220/23/3/1365) · [Pinned third-party implementation](https://github.com/octavianmm/ecg-arrhythmia-tflite-repro/blob/503c313afae366f2d027f05a748b49c49df594b5/mfcnn_repro.py)

| Filter | AAMI output | DS1 train examples | DS1 validation examples | Of validation, record 201 | Cosine vs prior initializer |
|---|---|---:|---:|---:|---:|
| N | N | 17737 | 20365 | 1625 | 0.997 |
| L | N | 2492 | 1457 | 0 | 0.974 |
| R | N | 3697 | 86 | 0 | 1.000 |
| e | N | 0 | 16 | 0 | 0.967 |
| j | N | 6 | 10 | 10 | 0.976 |
| A | SVEB | 118 | 692 | 30 | 0.893 |
| a | SVEB | 0 | 100 | 97 | 0.840 |
| J | SVEB | 31 | 1 | 1 | 1.000 |
| S | SVEB | 0 | 2 | 0 | 0.783 |
| V | VEB | 1234 | 2449 | 198 | 0.967 |
| E | VEB | 0 | 105 | 0 | 0.751 |

The waveform means use observed biological subclasses. The prior four proxy slots used training-only parent means. The full-DS1 kernels admit validation labels through initialization. Record 201 provides 97 of 100 aberrated atrial beats (a) and 10 of 16 junctional escape beats (j). Its inclusion also creates patient overlap with DS2 record 202. The strict comparison uses training-only templates and excludes 201 at validation. Each variant, its template bytes and the observed source records are retained. [Raw template comparison](../results/m5-mfcnn-model6-reproduction/template-comparison.json) · [Figure-based template comparison](../results/m5-mfcnn-model6-reproduction/exact/figure-template-comparison.json)

### Figure 4 and signal scaling

An approximate color-trace readout aligns each panel with 64 sample positions. Averaged over the eleven panels, waveform RMSE versus the blue curves fell from 0.2609 to 0.0280 when each beat was divided by its own range. Red derivative RMSE fell from 0.0785 for the prior raw backward difference to 0.0322 for the forward difference divided by its own range. A difference of the waveform divided by waveform range instead gave 0.0552 for the backward derivative. Plot extraction and resampling introduce uncertainty. The text mentions normalization in its timing discussion and raw MLII in its data preparation section. The figure supports the range and alignment hypothesis for the **templates**. Whether the same scaling was used for every input beat remains unreported. The plot is forensic evidence only. [Template overlay](../results/m5-mfcnn-model6-reproduction/exact/figure4-derivative-comparison.png) · [Numerical comparison](../results/m5-mfcnn-model6-reproduction/exact/figure4-alignment.json)

## Partition, labels and RR

| Partition | Records | N | SVEB | VEB | Three-class total |
|---|---:|---:|---:|---:|---:|
| DS1 gradient training | 12 | 23,932 | 149 | 1,234 | 25,315 |
| Paper validation | 10 | 21,934 | 795 | 2,554 | 25,283 |
| Strict validation | 9 | 20,299 | 667 | 2,356 | 23,322 |
| DS2 | 22 | 44,259 | 1,837 | 3,221 | 49,317 |

The raw audit matched all five AAMI count columns in Table 2, including 51,021 DS1 and 49,712 DS2 total annotated beats in the five classes. The DS1 201/DS2 202 shared patient is documented by PhysioNet. Record 202 accounts for 55 of 1,837 DS2 SVEB beats. Fixing every SVEB decision on that record alone could add at most 2.99 percentage points to DS2 SVEB recall with all other predictions fixed. The record's inclusion in the template population can also change decisions on other records. DS2 uses the same 49,317 beat identities as the prior run. AAMI group codes, one-hot target positions, logits, argmax and confusion matrices use N, SVEB, VEB in that order. The eleven internal convolution channels follow the reference’s parent-grouped ordering. Softmax indices and template slots serve different roles. All 144 raw file hashes and the prior manifest matched. [Split comparison](../results/m5-mfcnn-model6-reproduction/split-comparison.json) · [Forensic audit](../results/m5-mfcnn-model6-reproduction/exact-audit.json) · [PhysioNet MIT-BIH directory](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm)

The feature order is pre/local, pre/global, post/local, post/global. Each mean uses completed gaps ending at or before the current beat, over at most 80 or 400 intervals. The post-gap appears only in the numerator. For the hand test at 400 intervals, the latest 80 gaps are 180 samples each and the earlier 320 gaps are 360 samples each. The means are 180 and 324 samples. With a pre-gap of 180 and post-gap of 540, the expected features are 1, 5/9, 3 and 5/3. The code uses raw 360 Hz annotation indices, so the units cancel. Each record starts fresh and uses neutral ratios for missing intervals. F and Q participate in the RR clock before dropping them from targets. The old order was a permutation. Permuting the four corresponding classifier blocks preserved the initial function in the regression. No class-index defect was found. [RR audit and distributions](../results/m5-mfcnn-model6-reproduction/rr-feature-audit.json) · [Six passing hand and implementation checks](../results/m5-mfcnn-model6-reproduction/exact/test-log.txt)

The raw signal uses physical MLII by electrode name, including the second lead on record 114, and polyphase 16/45 resampling. The nearest scaled annotation centers offsets −32…+31. Edge samples replicate where necessary. The source does not disclose its resampling kernel or tie and boundary handling. The third-party code drops boundary beats for RR and uses zero padding. The local convention retains endpoints with neutral unavailable RR, preserving Table 2’s count. No denoising or extra band-pass was added.

## Paired DS1 controls and final runs

The 1,267-parameter architecture, categorical cross-entropy, Adam at 0.001, 512 batch size, adaptive scheduling, early stopping and maximum of 500 epochs were fixed. There was no class weighting or resampling. Callback patience 20, reduction patience 6, factor 0.5 and floor 1e-6 are reproduction choices. The normalized-input and normalized-template-only hypotheses were selected for testing using Figure 4. Paired seeds 42 and 43 and their selection criteria were recorded before results. The validation-only decision selected **Full DS1, raw difference, macro-F1 monitor** for seeds 42–51. [Base experiment plan](../results/m5-mfcnn-model6-reproduction/exact/plan.json) · [Template-only plan](../results/m5-mfcnn-model6-reproduction/exact/hybrid-plan.json) · [DS1 selection](../results/m5-mfcnn-model6-reproduction/exact/selection.json)

On the paired full-validation comparison, the Figure 4 input scaling variant changed macro-F1 by -1.68 percentage points relative to raw. Normalizing the templates alone changed it by -1.38 points relative to the better base pilot. Loss-based checkpoint selection changed macro-F1 by -18.48 points under that preprocessing. These results establish the local sensitivity to preprocessing and checkpoint selection over the pilot seeds.

| Protocol | Runs | Full DS1 validation accuracy % | Full DS1 validation macro-F1 % | Full DS1 validation SVEB recall % | Shared-subset macro-F1 % |
|---|---:|---:|---:|---:|---:|
| Full DS1, range-scaled derivative, loss monitor | 2 | 89.14 | 46.85 | 1.76 | 48.07 |
| Full DS1, range-scaled derivative, macro-F1 monitor | 2 | 90.64 | 61.83 | 20.31 | 64.55 |
| Training-only templates, range-scaled derivative, paper validation | 2 | 90.61 | 60.38 | 17.74 | 62.83 |
| Full DS1, range-scaled templates and raw forward derivative | 2 | 90.72 | 62.12 | 21.13 | 64.79 |
| Full DS1, raw difference, loss monitor | 2 | 88.97 | 45.03 | 0.00 | 46.03 |
| Full DS1, raw difference, macro-F1 monitor | 10 | 91.10 | 67.77 | 30.10 | 71.23 |
| Training-only templates, raw difference, patient-disjoint validation | 2 | 90.64 | 60.92 | 16.16 | 63.58 |
| Training-only templates, raw difference, paper validation | 2 | 90.76 | 61.89 | 18.55 | 64.61 |

The full DS1 validation column includes 201 even for a checkpoint selected on the strict subset. Only the training-only, patient-disjoint configuration meets both strict safeguards. The shared-subset column provides common record IDs across cohorts. A full-DS1 initializer still used labels from those records. The prior patient-disjoint validation averaged 43.71% macro-F1 with loss monitoring and 69.53% with macro-F1 monitoring. The follow-up selected set changed shared-subset macro-F1 and SVEB recall by +1.71 and +5.65 percentage points. [Evaluation freeze](../results/m5-mfcnn-model6-reproduction/exact/evaluation-freeze.json)

The direct template comparison fixes the validation records and macro-F1 callback. It changes only the template population. Both rows use the same gradient-training beats and the raw derivative convention.

| Seed | Training-only macro-F1 % | Full DS1 macro-F1 % | Δ pp | Training-only SVEB recall % | Full DS1 SVEB recall % |
|---:|---:|---:|---:|---:|---:|
| 42 | 52.36 | 52.98 | 0.62 | 0.00 | 1.51 |
| 43 | 71.43 | 74.03 | 2.60 | 37.11 | 45.03 |

| Seed | Selected / trained epochs | Paper val macro-F1 % | Paper val SVEB recall % | Shared-subset macro-F1 % | Follow-up DS2 macro-F1 % | Follow-up DS2 SVEB recall % | Training s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 15/35 | 52.98 | 1.51 | 53.97 | 56.50 | 0.00 | 34.0 |
| 43 | 67/87 | 74.03 | 45.03 | 78.14 | 61.99 | 14.37 | 72.5 |
| 44 | 57/77 | 72.24 | 38.62 | 76.25 | 60.19 | 8.60 | 75.6 |
| 45 | 108/128 | 72.18 | 37.86 | 76.23 | 55.62 | 3.38 | 84.2 |
| 46 | 76/96 | 72.71 | 43.14 | 76.76 | 59.41 | 10.13 | 90.2 |
| 47 | 243/263 | 72.51 | 40.00 | 76.60 | 55.28 | 2.83 | 213.4 |
| 48 | 117/137 | 63.98 | 21.89 | 67.27 | 59.68 | 6.75 | 127.4 |
| 49 | 79/99 | 66.08 | 25.53 | 69.50 | 59.27 | 6.59 | 73.9 |
| 50 | 143/163 | 65.33 | 24.15 | 68.67 | 57.33 | 4.52 | 151.3 |
| 51 | 98/118 | 65.64 | 23.27 | 68.94 | 60.13 | 7.19 | 111.6 |

The final cohort trained on the MacBook Air M4 CPU with TensorFlow 2.20.0 and Keras 3.13.1. Mean training and restored-checkpoint verification time was 103.4 seconds per run, with a 34.0–213.4 second range. Peak worker high-water RSS was 840 MiB. No external GPU was used.

## SVEB error analysis

All seeds used **149 training SVEB beats**. Strict validation contains 667. Paper validation contains 795. DS2 contains 1,837. Each cell below gives predicted SVEB / true positive / false negative / false positive counts. The per-seed result files contain the full 3 × 3 matrices and all prediction counts.

| Seed | Prior DS2 | Follow-up paper validation | Follow-up DS2 |
|---:|---:|---:|---:|
| 42 | 3 / 0 / 1837 / 3 | 18 / 12 / 783 / 6 | 1 / 0 / 1837 / 1 |
| 43 | 151 / 11 / 1826 / 140 | 429 / 358 / 437 / 71 | 984 / 264 / 1573 / 720 |
| 44 | 465 / 103 / 1734 / 362 | 350 / 307 / 488 / 43 | 601 / 158 / 1679 / 443 |
| 45 | 301 / 44 / 1793 / 257 | 355 / 301 / 494 / 54 | 361 / 62 / 1775 / 299 |
| 46 | 537 / 81 / 1756 / 456 | 441 / 343 / 452 / 98 | 723 / 186 / 1651 / 537 |
| 47 | 392 / 45 / 1792 / 347 | 372 / 318 / 477 / 54 | 389 / 52 / 1785 / 337 |
| 48 | 872 / 165 / 1672 / 707 | 328 / 174 / 621 / 154 | 742 / 124 / 1713 / 618 |
| 49 | 385 / 72 / 1765 / 313 | 329 / 203 / 592 / 126 | 747 / 121 / 1716 / 626 |
| 50 | 528 / 82 / 1755 / 446 | 347 / 192 / 603 / 155 | 539 / 83 / 1754 / 456 |
| 51 | 397 / 98 / 1739 / 299 | 296 / 185 / 610 / 111 | 817 / 132 / 1705 / 685 |

The follow-up DS2 confusion matrix sums ten decisions per beat. Row totals are 442,590 N, 18,370 SVEB and 32,210 VEB.

| Truth | Predicted N | Predicted SVEB | Predicted VEB |
|---|---:|---:|---:|
| N | 428,626 | 4,631 | 9,333 |
| SVEB | 4,589 | 1,182 | 12,599 |
| VEB | 3,774 | 91 | 28,345 |
On DS2 record 232, the follow-up correctly detected 211 of 13,820 SVEB decisions across ten checkpoints. This record supplies 1,382 of DS2’s 1,837 SVEB beats.

The first verified methodological mismatch was the initialization data. Four class-specific templates were replaced with parent averages and the other seven excluded the rest of DS1. The recovered convention materially changes the morphology of some channels. In the prior DS2 predictions, 13,228 of 17,669 missed SVEB decisions were called VEB. The new DS1 feature audit also found a distribution shift: median post/global was 1.07 for training SVEB and 0.73 in paper validation. On paper-validation SVEB beats misclassified as VEB, the final Dense layer’s mean-of-seed-median SVEB-minus-VEB contributions were -1.20 logits from ECG and -2.05 from RR. The mean output-bias difference was -0.04. The decomposition is conditional on the observed errors. It characterizes branch behavior without establishing causality. The experiments quantify the template and callback effects while leaving the source of the full published gap unresolved. [RR distributions](../results/m5-mfcnn-model6-reproduction/rr-feature-audit.json) · [Per-seed filter and logit audit](../results/m5-mfcnn-model6-reproduction/exact/branch-audit.json)

The [Week 1 M5 record](week1-results.md) provides the existing five-output baseline. This follow-up reproduces the three-class research task. DS2 had been observed in the previous reproduction, and the final follow-up was frozen using DS1. No DS2 prediction influenced the settings or selected seeds. [Reproduction commands](../results/m5-mfcnn-model6-reproduction/exact/README.md) · [Follow-up SHA-256 manifest](../results/m5-mfcnn-model6-reproduction/SHA256SUMS-exact.txt)
