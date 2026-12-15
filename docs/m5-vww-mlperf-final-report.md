# M5 Visual Wake Words production

**RUNNING · 0/5 checkpoints verified.** TinyFault custom 80/10/10 image-level split on Apple M4 CPU.

The original vww01 device index overlaps upstream gradient training. All 1,000 indexed photographs are excluded. The 80% and 85% targets apply to this custom split. The historical MIT-BIH ECG experiment remains separate.

## Split and recipe

| Partition | No person | Person | Total |
|---|---:|---:|---:|
| train | 44,785 | 42,112 | 86,897 |
| validation | 5,597 | 5,264 | 10,861 |
| test | 5,597 | 5,264 | 10,861 |

All 108,619 eligible images are accounted for. The seed 20261215 split has zero shared COCO IDs, encoded or decoded hashes, and identified duplicate groups. The scope is image-level. Person identities are unavailable.

The unchanged MLCommons MobileNetV1 source at 4addd0fa08d216e20637637874e084895f289da4 uses alpha 0.25, 96 × 96 RGB, FP32, batch 32, categorical cross-entropy, and a fresh Adam for each of 20 epochs at 0.001, 10 at 0.0005, and 20 at 0.00025. The external adapter replaces membership slicing and adds seed control and telemetry. The original preprocessing and augmentation, including validation augmentation, are retained. The final epoch is used.

The adapter smoke completed 72 optimizer updates across all stages in 25.8 s and peaked at 995 MiB RSS. Its weights are excluded from production.

## Five-seed production

| Seed | Status | Epochs | Initial batch loss | Final loss | Train | Validation | Held-out Top-1 | Time | Peak RSS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | running | — | — | — | — | — | — | — | — |
| 1 | pending | — | — | — | — | — | — | — | — |
| 2 | pending | — | — | — | — | — | — | — | — |
| 3 | pending | — | — | — | — | — | — | — | — |
| 4 | pending | — | — | — | — | — | — | — | — |

Latest logged result for seed 0, epoch 5. Validation accuracy 73.65%, epoch time 334.1 s and peak RSS 941 MiB.

The latest independently hashed progress checkpoint is seed 0, epoch 5. [Checkpoint](../results/m5-vww-mlperf/checkpoints/custom-seed-0/progress/epoch-05.h5)

The test partition remains behind the five-checkpoint freeze gate. Accuracy targets and final edge measurements are pending.

[Split audit](../results/m5-vww-mlperf/splits/split_audit.json) · [Summary](../results/m5-vww-mlperf/summary.json) · [Per-seed metrics](../results/m5-vww-mlperf/per_seed_metrics.csv) · [Checkpoints](../results/m5-vww-mlperf/checkpoints/) · [Confusion matrices](../results/m5-vww-mlperf/confusion_matrices/) · [Manifest](../results/m5-vww-mlperf/reproduction_manifest.json) · [SHA-256 inventory](../results/m5-vww-mlperf/SHA256SUMS.txt) · [Historical upstream holdout audit](../results/m5-vww-mlperf/history/leakage-preflight/docs/m5-vww-mlperf-final-report.md)
