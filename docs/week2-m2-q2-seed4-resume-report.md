# M2 Q2 seed 4 resume report

14 December 2026 · TinyFault Week 2

**Training complete. Frozen D2 failed. D5 now has 40 of 50 completed runs.** The single authorized continuation applied 3,684 updates from persisted step 16 and completed epoch 10 at step 3,700. The Mac reproduced both the passing Top-1 gap and the failed prediction-agreement check. No further execution is scheduled.

[Production receipt](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/production-receipt.json) · [Updated 50-run matrix](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/updated-50-run-matrix.json) · [Mac verification](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac-verification.json) · [Evidence hashes](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/SHA256SUMS.txt)

## Selection and validation

The frozen rule selects the earliest maximum integer validation Top-1. Epochs 1 and 6 tied at 4,083/4,445. The engine retained epoch 1. Validation accuracy declined after epoch 6, reaching its lowest value at epoch 9. All 3,700 step losses were finite and ranged from 0.092209 to 0.862909.

| Checkpoint | Epoch | Step | Validation Top-1 | Supplementary Macro-F1 | Validation cross-entropy |
|---|---:|---:|---:|---:|---:|
| [Selected best.pt](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac/tinyfault-m2-q2-s4-resume-ea3rez/production/M2/Q2/seed-4/checkpoints/M2-s4-81c3fc9d90ac/best.pt) | 1 | 370 | 91.8560% | 91.8627% | 0.263728 |
| [Final last.pt](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac/tinyfault-m2-q2-s4-resume-ea3rez/production/M2/Q2/seed-4/checkpoints/M2-s4-81c3fc9d90ac/last.pt) | 10 | 3,700 | 88.5939% | 88.7434% | 0.372539 |

| File | SHA-256 |
|---|---|
| best.pt | `c6ae7bfc2708e9c8aea73c5267eec8dfd574975e242f972a383ad149cc888aa8` |
| last.pt | `2fa09aaf8bf13cf8c4153d4f6fa1d784901bcd0bda0a165a5a73651c045a062d` |

After epoch 10, the frozen once-only test used the selected checkpoint and recorded **91.9018% Top-1**. The [ledger](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac/tinyfault-m2-q2-s4-resume-ea3rez/production/M2/Q2/seed-4/checkpoints/M2-s4-81c3fc9d90ac/test_evaluation.json), selected SHA-256, Parquet result and final state agree. The independent CPU checks used only the 4,445 validation examples and reproduced the [selected](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/validation-verification.json) and [final](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/epoch10-validation.json) validation scores. Macro-F1 averages all 12 classes and has no role in selection or D2.

### D2 on the selected checkpoint

| Comparison | Reference Top-1 | Integer Top-1 | Absolute gap ≤ 0.001 | Predictions in agreement ≥ 99.9% |
|---|---:|---:|---:|---:|
| [Frozen campaign](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac/tinyfault-m2-q2-s4-resume-ea3rez/production/M2/Q2/seed-4/d2-agreement.json) | 91.8335% | 91.8560% | 0.000224972 pass | 4,390/4,445 · 98.7627% fail |
| Independent CPU reproduction | 91.8335% | 91.8560% | 0.000224972 pass | 4,390/4,445 · 98.7627% fail |
| Supplementary deployment comparison | 91.8560% | 91.8560% | 0 | 4,445/4,445 · 100% |

The two frozen paths differ by one correct classification in aggregate, yet disagree on 55 individual predictions. At most four disagreements are allowed. The supplemental deployment implementation matches all 12 stored activation boundaries and shares simulator arithmetic. Its result cannot establish an independent frozen D2 pass.

### Epoch history

Training loss is the unweighted mean of 370 logged batch losses per epoch, including the original first 16 steps once. [Validation cross-entropy](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac/tinyfault-m2-q2-s4-resume-ea3rez/validation.jsonl) is a supplementary observation calculated from dequantized integer output codes. The worker observed returns during existing validation calls. It did not change the frozen evaluator, scoring or training batches.

| Epoch | Global step | Training loss | Validation cross-entropy | Validation Top-1 |
|---:|---:|---:|---:|---:|
| 1 | 370 | 0.301114 | 0.263728 | 91.856018% |
| 2 | 740 | 0.293390 | 0.255191 | 91.653543% |
| 3 | 1,110 | 0.295146 | 0.285404 | 91.721035% |
| 4 | 1,480 | 0.296497 | 0.265417 | 91.406074% |
| 5 | 1,850 | 0.298878 | 0.280151 | 91.676040% |
| 6 | 2,220 | 0.296580 | 0.263040 | 91.856018% |
| 7 | 2,590 | 0.296578 | 0.386979 | 89.111361% |
| 8 | 2,960 | 0.291988 | 0.346656 | 89.471316% |
| 9 | 3,330 | 0.294635 | 0.522240 | 86.276715% |
| 10 | 3,700 | 0.299717 | 0.372539 | 88.593926% |

## Restoration, timing and resources

The [restore record](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac/tinyfault-m2-q2-s4-resume-ea3rez/restored.json) shows equality of all 12 fields before the first update, including the optimizer, scheduler, sampler at epoch 0 cursor 16, loader generator, and Python, NumPy, CPU and CUDA RNG state. The CUDA state had words (4, 640) and SHA-256 `c457be13473baee18529560c3f929bdab58cf0c632eaf2375421393f320f39da`. The [replay check](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac/tinyfault-m2-q2-s4-resume-ea3rez/replay.json) and independent log comparison found exact agreement on step, epoch, run identity, loss and silence provenance for all 354 re-executed updates, 17–370. The historical log was used only for comparison.

The worker ran from 08:10:39.910 to 08:29:56.774 Tehran time. [Phase markers](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac/tinyfault-m2-q2-s4-resume-ea3rez/phases.jsonl) measure elapsed seconds from worker start. [Setup](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac/tinyfault-m2-q2-s4-resume-ea3rez/launch.json) took 76.842 seconds before that clock started.

| Milestone | Seconds from worker start |
|---|---:|
| Parent verified | 3.918 |
| Imports complete | 5.657 |
| CUDA and frozen identity verified | 6.871 |
| Scratch inputs verified | 113.167 |
| Training dataset and model ready | 117.335 |
| State restored | 117.621 |
| First resumed update, step 17 | 119.410 |
| Historical replay verified | 164.352 |
| Periodic save at step 2,519 | 717.617 |
| Training engine complete | 1,101.259 |
| Seed archive ready | 1,155.454 |
| Worker exit 0 | 1,156.864 |

[Staging](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac/tinyfault-m2-q2-s4-resume-ea3rez/staging.json) took **106.292 s**, including 87.091 s of parallel copy and verification. The Mac matched all 42,410 paths and hashes (1,347,595,695 bytes) to the frozen manifest and recomputed all split order hashes. The first update came **1m59.410s** after worker start, or 3m16.253s including setup. The original worker took 37m27.381s. The two attempts began at different steps, so this is an observed startup comparison without attributing the entire improvement to copying.

The [terminal receipt](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac/tinyfault-m2-q2-s4-resume-ea3rez/terminal.json) records 19m16.864s of worker time and **20m33.706s** with setup, within 45 minutes. Cumulative engine time was 990.858 s, including 7.261 s restored from the parent. The continuation added 983.598 s on the engine clock, which includes evaluation and checkpoint work.

[Quota](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/session.json) increased from 2,788.425 to 4,038.409 seconds, a **20m49.984s** charge including platform overhead. Reservation returned to zero. This is consistent with a single session charge on a [two-T4 host](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac/tinyfault-m2-q2-s4-resume-ea3rez/gpu-allocation.csv). One Tesla T4 was visible to PyTorch, with no distributed process. Sampled utilization peaked at 22% and device memory at 393 MiB. Minimum free output and scratch space were 19,957 and 2,565,087 MiB respectively. These samples do not measure continuous utilization.

Automatic approval timeouts and a stale browser stream interrupted live visibility. All 47 [worker samples](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac/tinyfault-m2-q2-s4-resume-ea3rez/monitor.jsonl) matched the recovered [Kaggle console](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac/kaggle-execution.log). The worker continued logging and enforcing its own deadline. Its [stderr](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac/tinyfault-m2-q2-s4-resume-ea3rez/stderr.log) was empty. [Stdout](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac/tinyfault-m2-q2-s4-resume-ea3rez/stdout.log) and [training events](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac/tinyfault-m2-q2-s4-resume-ea3rez/production/M2/Q2/seed-4/logs/M2-s4-81c3fc9d90ac/events.jsonl) are preserved.

## Independent backup and integrity

The standalone SDK and individual file host returned HTTP 403. The Kaggle web API delivered the [original output ZIP](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/results.zip) for session 382560257. Its CRC and 51 names matched the expected inventory. All 50 files covered by the worker manifest passed SHA-256 verification. The remaining file was the manifest itself.

| Mac artifact | SHA-256 |
|---|---|
| Kaggle ZIP | `c433c0177a954c4069c25bc21e3575f1c13f962902c1141c83a5534dfae51925` |
| [Kaggle seed archive](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac/tinyfault-m2-q2-s4-resume-ea3rez/backups/M2/Q2/seed-4/seed.tar.gz) | `581bfaa0334ed7b6dad0d4a5912c276b20287c792eef2e2c67549b0229f1b918` |
| [Mac evidence archive](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac-seed4-resume-evidence.tar.gz) | `c415ca8cc3a66b68acd28272663ce1fc880b4ce3bb0e6d996cef3e98252a692f` |

Both gzip integrity checks passed. All 13 seed archive members matched the corresponding production files. The [Mac archive verification](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/mac-archive-verification.json) reread and hashed all 53 members, including the console and download receipt. The original 31 outputs and 47 parent manifest entries remain intact. Both private Kaggle versions were left unchanged.

The verifier checked ZIP integrity, strictly loaded the model, Adam and scheduler, and checked finite values, sampler, observer counts and clipping epoch for the selected, final, ten epoch and [periodic](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/extra-checks.json) checkpoints. The selected and final model and optimizer states match snapshots 1 and 10 respectively. Final Adam step was 3,700, scheduler epoch 10, learning rate 0.0001 and sampler cursor zero. The epoch-10 snapshot precedes the final completion and test receipt.

## D5 and outstanding decisions

The [new matrix](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/updated-50-run-matrix.json) changes only M2 Q2 seed 4. The previous 39-run matrix remains immutable. M2 has **10/10** complete and D5 has **40/50**. All ten remaining slots belong to M1. Across completed rows the [rollup](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/d5-aggregates.json) counts 9/40 original D2 passes and 39/40 under the broader review that includes supplemental comparisons. M2 has 0/10 original passes. The reviewed counts cannot close the frozen D2 gate.

The [five-seed M2 Q2 aggregate](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/m2-q2-aggregate.json) gives validation Top-1 **91.6130% ± 0.6852 percentage points** and once-only test Top-1 **90.5521% ± 1.1920 points** (sample SD). Validation is 1.7818 points below the 93.3948% FP32 mean, within the five-point Q2 review threshold. M2 still requires resolution of the original D2 disagreements and D1 folding. Final Week 2 acceptance and D7 reconciliation remain open.

## Identity and controls

The [private continuation](https://www.kaggle.com/code/pouyanshaams/tinyfault-m2-q2-s4-resume-ea3rez) is Kaggle notebook 152005370, version 1. Attempt `tinyfault-m2-q2-s4-resume-ea3rez` belongs to logical run `M2-s4-81c3fc9d90ac`. Its [parent](https://www.kaggle.com/code/pouyanshaams/tinyfault-m2-q2-seed-4-20261214-qycdok) is notebook 151931991, version 1. The original [partial receipt](../results/week2-m2-q2-s4-20261214.QyCdOK/authorized/seed4-partial-receipt.json) and [Mac archive](../results/week2-m2-q2-s4-20261214.QyCdOK/authorized/mac-seed4-evidence.tar.gz) are preserved.

The [recovery plan](week2-m2-q2-seed4-recovery-plan.md) identified step 16 as the only persisted boundary. The resume worker copied the checkpoint and only the 20 log lines ending at the step-16 pause into a separate tree. The 354 later observations from the first attempt serve as replay checks. They contribute no saved weights and no extra D5 row. The continuation invokes the original training session with an explicit resume path and a progress callback, with no branch for fresh initialization. The original campaign finalizer performs the prescribed validation comparison. The owner separately authorized the single frozen held-out evaluation after epoch 10. The Mac verifier reads the existing ledger and uses validation inputs only.

| Frozen item | Identity |
|---|---|
| Parent checkpoint | `ac8bba0f5430bbfb374ec4506237800ef0f9f008e50c62299f0734a85e3c4c5d` |
| Seed-4 FP32 initializer | `abc438cd3e797c7da6a9ee92b57a74e15fdb60ed6ae58317bb4d5dc7d6dacc3d` |
| Resolved config | `9132541e7f97521b3074b0d6a16f8ce765dfedc9811e575a8ea8213a16ff7264` |
| Production source | `e2186fc5d02678f4c3b9ba36d0d30dc3b62ce67aad2788dc26fa9d6606bc2640` |
| Worker environment | `9734c8a75bda4e04593672c403e81e0baceb0dc5e0fb0cff9ea7821abdf64663` |

The repeated [CPU inventory](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/checkpoint-audit.json) matched the earlier audit byte for byte. It checked all 12 payload fields, 102 model entries, 10 Adam buffers with first and second moments, constant scheduler, observer and clipping state, sampler cursor and RNG streams. CPU replay reproduced 130 silence draws through step 16 and 2,947 afterward. The original checkpoint had one CUDA RNG state. No step-370 weights exist from the parent, so full bitwise CUDA equivalence cannot be established.

The pinned recipe is Speech Commands v0.02 DSCNN, W4/A8, Adam at 0.0001, batch size 100, ten epochs, FP32 cross-entropy, no loader workers. The [submitted worker](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/continue_seed4.py) derives its inventory from the frozen split IDs, silence metadata, background lists, config and published hashes. It uses 32 I/O threads. Speech, noise and list paths are verified at the source and after copying into scratch. Only training examples enter optimizer batches.

| Split | Speech WAVs | Noise WAVs | Generated silence | Examples |
|---|---:|---:|---:|---:|
| Training | 33,846 | 4 | 3,077 | 36,923 |
| Validation | 4,074 | 1 | 371 | 4,445 |
| Test | 4,482 | 1 | 408 | 4,890 |

The two official lists bring the expected file count to 42,410. The original order hashes are in the [inventory checks](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/local-checks.log). The GPU gate requires Python 3.12.12, PyTorch 2.10.0+cu126, CUDA_VISIBLE_DEVICES=0 and exactly one visible Tesla T4. The submitted notebook has a 2,700-second hard cap. Its supervisor requests a safe pause at 2,460 seconds and reserves time to flush and hash outputs.

## Regression tests and remaining scope

[Eleven CPU infrastructure tests](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/cpu-tests.log) and [three M2 deployment regression tests](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/m2-cpu-regression.log) passed. The previous [Week 2 closeout](week2-final-closeout-report.md) remains a historical snapshot. Other open issues include D1 folding discrepancies on M1, M2, M3 and M5, the M4 Q1 seed-1 D2 miss, M1 stability and trained D3 parity, and M3/M5 Q1 quality. This attempt does not authorize work on those items. D6 was left intact.
