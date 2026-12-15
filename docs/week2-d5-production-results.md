# Week 2 D5 QAT production results

This is an in-progress record of the frozen 50-run matrix. Completed runs enter the generated result table only after checkpoint, ledger, comparison and backup verification. The pipeline and prerequisite checks are documented separately. [QAT production lifecycle](week2-qat-production-pipeline.md)

## M1 Q1 seed 0

The private version 4 notebook verified Tesla T4, PyTorch `2.10.0+cu126`, Python `3.12.12`, strict FP32 forward/backward and the published FP32 initializer. The CUDA worker saw one T4. Fresh-process recovery advanced the run from step 15 to step 16.

The run completed two full integer-validation epochs and stopped during validation for epoch 3 after logging optimizer step 1,056. D2 refused layer `stacks.0.first.0`, output channel 1, at integer multiplier conversion. The effective scale ratio was `3.74567077803864e+16`, which required left shift `56` against the D2 maximum of `30`. The held-out ledger was absent. The last committed state is epoch 2 at step 704.

Validation accuracy was 0.0972 and 0.1000 at epochs 1 and 2. An independent validation-only replay of the epoch-2 checkpoint predicted class index 2 on all 5,000 inputs in both fake-quant and D2. The audit independently recomputed the original training and validation IDs and training-only normalization. The mean logged training loss rose from 2.948 in epoch 2 to 1.264×10⁹ in epoch 3. These measurements establish training collapse and an unsupported D2 representation for the failing snapshot. They leave the cause of the collapse open. Repeating the same unsafe conversion or changing quantization rules would require a scientific decision.

All 22 output receipts matched. An independent backup of the partial run and its receipt has archive SHA-256 `1f9841662f4f0c88739063bb5b8c66151b285ff4b9d74d2d94ad96b3be896fdd`. The 22 receipts, checkpoint hashes, raw execution log and replay evidence are in `results/week2-qat-production-20261211/`. [Private M1 notebook](https://www.kaggle.com/code/pouyanshaams/tinyfault-d5-m1-qat-20261211)

## Independent models and reporting

- All five M4 Q1 seeds completed on the Mac CPU and their independent backups verified. Four met the frozen D1/D2 agreement criteria. Seed 1 agreed on 1,450 of 1,453 predictions and its absolute Macro-F1 difference was 0.0006803661. M4 Q2 is running in the same CPU runtime.
- M4 Q1's validation Macro-F1 was 0.963088 ± 0.014899 and test Macro-F1 was 0.933908 ± 0.004304, with sample standard deviations. The validation delta against Week 1 FP32 was −0.003496. These values are reproduced from the five source Parquet files in [the generated comparison table](../results/week2-qat-production-20261211/snapshot-02/comparison.md).
- The M4 Q1 validation median was seed 4, epoch 1. Final D3 matched all 14,000 tensor frames and eight fixed-point parameter frames across 1,000 frozen validation examples. All final parity artifact hashes verified. [M4 final D3 evidence](../results/week2-qat-production-20261211/final-d3/M4/parity.json)
- M2 has a dedicated private T4 notebook with the original corpus and verified FP32 output attached by reference. Kaggle still reports the submission as queued with zero quota reserved. Its launch script verifies all five original FP32 initializer hashes and the published manifest bytes before training. [Private M2 notebook](https://www.kaggle.com/code/pouyanshaams/tinyfault-d5-m2-qat-20261211)
- M5 and M3 are queued serially behind local M4. They use the same pinned native CPU runtime within each cohort. A local worker runs final parity for each complete Q1 cohort. The M3 training and validation cache paths use existing verified entries without writing to the Week 1 cache.

The [campaign summary generator](../scripts/qat_campaign_summary.py) reads verified original per-run Parquet records. It emits per-seed JSON/Parquet, cohort aggregates and a generated FP32 comparison when each five-seed cohort completes. Partial cohorts contribute per-seed rows and pending status. Final D3 checks use each model's actual Q1 validation median.

Immediately before the M2 submission Kaggle reported `21,149.608` GPU seconds remaining, with refresh on December 12 at 03:30 Tehran time. The account usage increased by 372.248 seconds since the initial M1 check, across its attempted versions.

The frozen Week 1 artifacts and D1–D4 arithmetic are preserved. All completed seeds used validation-only checkpoint selection. The experiment totals at the report snapshot are five verified runs of the intended 50, one interrupted M1 run preserved at its last committed checkpoint, and one verified final D3 model of five.
