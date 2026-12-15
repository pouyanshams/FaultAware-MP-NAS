# Week 2 QAT production lifecycle

## Integer validation and checkpoint selection

The previous CLI entered QAT only with a diagnostic epoch budget. It selected checkpoints using fake-quantized validation and exited before the final test evaluation. The production CLI now uses the frozen Q1 and Q2 recipes. Every new seed verifies and loads its matching Week 1 FP32 `best.pt` and starts a fresh optimizer and scheduler.

Each completed epoch is evaluated against the complete validation split with a frozen CPU snapshot and the existing D2 simulator. Validation retains the original classifier metrics and the original M3 clip-level mean reconstruction error and mean machine AUC. The snapshot cannot update training observers, clipping, optimizer, scheduler or sampler, and the engine restores the training RNG after evaluation. Higher integer validation scores select the best checkpoint. An exact tie retains the earliest epoch.

The selected checkpoint includes model, optimizer, scheduler, sampler, RNG, observers and clipping. The engine records the selected checkpoint SHA-256 in the committed recovery state and Parquet metadata. A separately staged best checkpoint can be recovered if the process stops between writing the new recovery state and publishing the selected checkpoint.

## Held-out evaluation and recovery

The production dataset adapter authenticates the published manifests and retains the original split IDs, order and preprocessing. It opens raw inputs for a split when that split is first requested and verifies their published receipts. Training and validation never request the held-out loader.

After the final epoch the engine rechecks the selected checkpoint hash. A locked, durable ledger records the evaluation as started before it loads held-out inputs. The ledger binds the run, selected epoch, exact checkpoint SHA-256, configuration, complete split, test split, preprocessing and D2 backend. Resume reuses a committed metric and rejects a ledger left in a started state. A corrupt checkpoint, changed identity or explicit duplicate evaluation is rejected.

[scripts/qat_campaign.py](../scripts/qat_campaign.py) launches one production seed in separate processes, checks that it advances from its saved recovery boundary, and verifies the completed checkpoint and held-out ledger against Parquet. It runs an independent full-validation fake-quant versus D2 comparison and creates a separately verifiable archive of the seed outputs. The full uninterrupted-versus-resumed numerical comparison was exercised by the CPU regression suite on a deterministic fixture.

## Verification

| Evidence | Result |
| --- | --- |
| Full CPU suite, Python 3.12.12 and PyTorch 2.10.0 | 167 tests passed in 47.494 s |
| New production lifecycle tests | Seven, covering both Q1 and Q2 over all five model architectures, state isolation, earliest ties, interrupted best-checkpoint publishing, exact fresh-process recovery, once-only evaluation and held-out access |
| Original FP32 initializers | 25/25 verified against publication receipts, loaded strictly and checked for finite tensors |
| Week 1 publication | 63/63 SHA-256 receipts matched |
| D1–D4 preservation | 48 protected pre-existing files matched their pre-change hashes. The seven D4 source receipts and nine D4 artifact receipts also matched. |
| M2 preliminary real-data D3, private notebook version 9 | 49/49 retained SHA-256 receipts matched. Evidence records 1,000 validation examples, 15,000 matched tensor frames and all 11 fixed-point parameter frames. |

The new integration does not resolve D1's previously documented strict FP32 folding-equivalence limits. D2 training arithmetic, the TFLM reference build and fault semantics are the same implementations covered by the existing evidence. Preliminary D3 parity tests use the earlier diagnostic states. Final parity requires each model's actual validation-median Q1 checkpoint.

## D5 execution

The first submission targets M1 Q1 seed 0 on the private notebook `pouyanshaams/tinyfault-d5-m1-qat-20261211`. The Kaggle MCP saved version 1 privately but omitted its data references. Kaggle's SDK attached the two existing private inputs to the same notebook. Version 2 stopped at NVIDIA-SMI with exit code 12 and the exact diagnostic `NVIDIA-SMI couldn't find libnvidia-ml.so library in your system.` The error occurred before data loading or optimizer updates. All three output receipts from that attempt were verified. Version 3 retained Kaggle's driver-library search path and returned the same verified error. Both versions used the Kaggle CPU image. Version 4 uses the exact pinned GPU image from the completed M2 FP32 T4 campaign, with the same source archive and private data references.

A zero-update M1 operator benchmark on one Mac CPU thread under PyTorch 2.10.0 timed six batches of 128 frozen validation inputs. The median was 1.215 s per batch, or about 47.44 s for 5,000 examples. This extrapolates to approximately 3.95 h for the 300 M1 per-epoch validation passes on that host alone. Kaggle CPU speed, optimizer work, final test, D2 comparison, backup and D3 parity add uncertainty to campaign scheduling. The quota check before the first submission showed 21,521.856 GPU seconds available, with a reset on December 12 at 03:30 Tehran time.

The bounded timing is an operator projection. Preprocessing, feature reads, training, final test, backups and parity have separate costs.

| Model | Timed real examples or windows | Extrapolated complete validation, one Mac CPU thread | Extrapolated validation for both five-seed profiles |
| --- | ---: | ---: | ---: |
| M1 | 768 examples | 47.44 s | 3.95 h |
| M2 | Cloud validation data | Unmeasured | Unmeasured |
| M3 | 2,380 windows | 42.03 s | 2.34 h |
| M4 | 384 examples | 1.63 s | 0.09 h |
| M5 | 1,536 examples | 8.28 s | 0.35 h |

The frozen Q1 criterion is a five-seed mean validation score at most 0.01 below FP32. Q2 is reported against FP32 using its measured scores. Per-seed quality reports and aggregates need completed run records.

## Final D3 and D6

Final D3 uses the five validation-selected Q1 checkpoints per architecture to identify the actual median seed, then applies the frozen 1,000-example comparison. For M3 it uses every window in the selected clips. M2 requires its real Speech Commands validation inputs.

D6 is gated on verified D4, the complete M2 Q1 cohort, full M2 D2 agreement, final bit-exact median-Q1 D3 parity and verification of that checkpoint. It requires one clean baseline and 60 fault trials, each on all 4,445 validation examples. No Week 3 resource estimate should be inferred from synthetic D4 results.

Local logs and checksum evidence are in `results/week2-qat-production-20261211/`. The original Week 1 and preliminary D3 artifacts remain the source for their historical results.
