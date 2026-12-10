# Week 1 — Interim FP32 Reference Results

Date: December 11, 2026

## 1. Overview

This report records the current status of the five FP32 reference-model campaigns defined in the Week 1 plan.

Each production campaign uses five seeds (0–4). Aggregate standard deviations are sample standard deviations (ddof=1).

At this checkpoint, 20 of 25 planned production runs are complete.

## 2. Aggregate Results

| Model | Dataset | Metric | Validation Mean | Validation Sample SD | Test Mean | Test Sample SD | Campaign |
|---|---|---|---:|---:|---:|---:|---|
| M1 | CIFAR-10 | Accuracy | 0.89456 | 0.00357 | 0.88890 | 0.00264 | Complete |
| M2 | Speech Commands V2 | Accuracy | Pending | Pending | Pending | Pending | Environment blocked |
| M3 | ToyCar | Mean machine ID ROC-AUC | 0.83046 | 0.00534 | 0.80948 | 0.00655 | Complete |
| M4 | UCI HAR | Macro-F1 | 0.96658 | 0.00754 | 0.93217 | 0.00867 | Complete |
| M5 | MIT-BIH | Macro-F1 | 0.36562 | 0.02479 | 0.36974 | 0.02316 | Complete; stability gate failed |

## 3. Per-Model Status

### M1 — CIFAR-10 / ResNet-8

- Seeds completed: 5/5
- Validation accuracy: 89.456%
- Test accuracy: 88.890%
- Validation sample SD: 0.00357
- Stability criterion (SD < 0.01): PASS
- Initial validation target (85%): achieved
- Execution status: COMPLETE

The campaign artifacts and provenance are already tracked in the repository under `results/M1-CIFAR10/`.

### M2 — Speech Commands V2 / DS-CNN

- Seeds completed: 0/5
- Dataset preflight: successful
- Audio paths inspected: 105,829
- Split overlap check: passed
- MFCC and DataLoader checks: passed
- Training status: not started

The T4 diagnostic was blocked during dependency installation. The reported issue involved `torch==2.10.0+cu126` and the unavailable `setuptools==80.9.0` package through the configured index.

No optimizer updates were executed. This is an environment setup issue, not a failed training experiment.

Production remains pending successful environment verification and diagnostic execution.

### M3 — ToyCar / Fully Connected AutoEncoder

- Seeds completed: 5/5
- Validation mean ROC-AUC: 0.83046
- Test mean ROC-AUC: 0.80948
- Validation sample SD: 0.00534
- Stability criterion (SD < 0.01): PASS
- Initial validation target (0.85): not reached
- Execution status: COMPLETE

The campaign is accepted as a completed FP32 reference experiment. The observed result is retained without retraining.

### M4 — UCI HAR / 1D-CNN

- Seeds completed: 5/5
- Validation Macro-F1: 0.96658
- Test Macro-F1: 0.93217
- Validation sample SD: 0.00754
- Stability criterion (SD < 0.01): PASS
- Execution status: COMPLETE

No separate external quality threshold was specified in the initial Week 1 plan.

### M5 — MIT-BIH / 1D-CNN

- Seeds completed: 5/5
- Validation Macro-F1: 0.36562
- Test Macro-F1: 0.36974
- Validation sample SD: 0.02479
- Stability criterion (SD < 0.01): FAIL
- Execution status: COMPLETE; stability gate failed

The original campaign results are preserved. No retraining or configuration changes are included in this interim release.

The relatively low Macro-F1 and across-seed variability should be considered in subsequent analysis.

No separate external quality threshold was specified in the initial Week 1 plan.

## 4. Stability Summary

The initial stability criterion is a validation sample standard deviation strictly below 0.01.

| Model | Validation Sample SD | Stability |
|---|---:|---|
| M1 | 0.00357 | PASS |
| M2 | Pending | Pending |
| M3 | 0.00534 | PASS |
| M4 | 0.00754 | PASS |
| M5 | 0.02479 | FAIL |

Campaign completion and quality/stability acceptance are reported separately.

## 5. Execution Progress

| Model | Completed Seeds | Total Seeds | Status |
|---|---:|---:|---|
| M1 | 5 | 5 | Complete |
| M2 | 0 | 5 | Environment blocked |
| M3 | 5 | 5 | Complete |
| M4 | 5 | 5 | Complete |
| M5 | 5 | 5 | Complete; stability gate failed |
| Total | 20 | 25 | In progress |

## 6. Provenance

The machine-readable aggregate files retain configuration, preprocessing, split, source and environment hashes.

Important source provenance distinction:

- M1 was executed with source Git SHA `81a25f5ca2a9f07e2e7089a3ea9ba7d1c3abe393`. Its aggregate records `git_dirty: true`.
- M3, M4 and M5 record source Git SHA `1ce9d08f90b585ea02f7d15c77027cb423ce48f6`.
- M3 used CPU.
- M4 and M5 used Apple MPS.

These differences are retained rather than silently treating all campaigns as identical runtime executions.

## 7. Next Steps

1. Repair and verify the M2 Kaggle/T4 environment.
2. Complete the bounded M2 diagnostic and, if successful, continue its approved five-seed production campaign.
3. Preserve existing M1, M3, M4 and M5 artifacts.
4. Investigate M5 class-wise performance and seed variability separately, without altering this reference release.
5. Complete the final Week 1 report after M2 and the remaining deliverables are resolved.

## 8. Artifact Locations

- M1: `results/M1-CIFAR10/`
- M3: `results/production/m3-toycar-cpu/results/`
- M4: `results/production/m4-uci-har-mps/results/`
- M5: `results/production/m5-mitbih-mps/results/`

The committed aggregate artifacts are intended to provide compact, reproducible records. Raw datasets, model checkpoints, caches and temporary execution files are not part of this interim Git release.
