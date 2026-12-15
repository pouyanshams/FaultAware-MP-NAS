# Week 2 D5 · QAT campaign readiness

**December 11, 2026, Tehran time. Production gate blocked. Zero of 50 QAT runs started.**

The existing QAT entry point only supports bounded D1 diagnostics. A resolved M1 Q1 launch check exited with code 2 before reading data or creating its output directory. The CLI required `--diagnostic-epochs`. In that mode the trainer records `evaluation_backend=fake_quant`, selects with fake-quantized validation, and ends as `diagnostic_complete` before the final test ledger is written. D2's integer validation function exists, but the training loop does not use it for selection. Removing the CLI guard alone would still leave the session guard, evaluation backend, and diagnostic completion path in place.

The campaign needs a production path that selects each epoch's checkpoint with D2 validation and routes the chosen checkpoint through the existing once-only final test ledger with D2 inference. D2 currently requires a frozen CPU model, so a GPU or MPS training path must hand off the exact frozen checkpoint state for integer evaluation. Production recovery, throughput, and the per-profile backup workflow remain unverified for that path. All five models share this blocker.

## D1–D4 verification

| Deliverable | Verified evidence and remaining work |
| --- | --- |
| D1 | Accepted for progression with its existing numerical limitations. The strict absolute `1e-5` real-checkpoint folding criterion remains unresolved for M1, M3, and M5. The M2 investigation used synthetic inputs. |
| D2 | The 135-test implementation milestone was recorded previously. The current suite passed. Full-validation agreement on the trained, validation-selected Q1 and Q2 checkpoints remains pending for every model. |
| D3 | All 57 existing evidence receipts verified. Real-input preliminary parity remains established for M1, M3, M4, and M5 on their frozen selections. M2 has synthetic-probe evidence. Final parity on each actual validation-median Q1 seed remains pending. |
| D4 | All nine diagnostic evidence receipts and seven source/report receipts verified. The current suite passed the six-mode, golden RNG, BER, injection placement, restoration, and single-weight shortcut tests. |

The complete CPU suite passed **160 tests in 47.287 seconds**. It includes the synthetic QAT fresh-process checkpoint test and exact QAT recovery across mid-epoch and final-batch interruption. This is diagnostic recovery evidence. Production integer selection, the once-only integer test path, and its recovery remain to be verified.

## FP32 checkpoint and dataset audit

All 25 original `best.pt` checkpoints were read after matching their recorded SHA-256 receipts. Each loaded strictly into its corresponding FP32 architecture. Every stored model tensor was finite. Run IDs, seeds, validation-selected epochs, resolved and scientific configuration hashes, training-source hashes, split hashes, and preprocessing hashes matched the archived campaign evidence. The audit also verified the immutable M1 and M2 archive hashes. No `last.pt` was used as a QAT initializer.

The original manifest and separate train, validation, and test split files agreed for every model. The audit recomputed each ordered split fingerprint and checked uniqueness and disjointness. It reproduced each preprocessing fingerprint from the frozen recipe, manifest details, and raw inventory. The published M2 manifest matched the original production manifest. This audit read split metadata only. It executed no held-out test inference.

| Model | Train / validation / test units | Observed validation input | Source initializers | Preliminary D3 |
| --- | --- | --- | ---: | --- |
| M1 CIFAR-10 | 45,000 / 5,000 / 10,000 images | `3×32×32` | 5/5 | 1,000 real images, exact |
| M2 Speech Commands v0.02 | 36,923 / 4,445 / 4,890 examples | `1×49×10` in the existing verified corpus evidence | 5/5 | Synthetic evidence only |
| M3 ToyCar | 4,000 / 1,231 / 1,228 clips | `340×640` in the inspected local clip | 5/5 | 1,000 real clips, 340,000 windows, exact |
| M4 UCI HAR | 5,899 / 1,453 / 2,947 windows | `9×128` | 5/5 | 1,000 real windows, exact |
| M5 MIT-BIH | 39,330 / 9,709 / 49,692 beats | `1×256` | 5/5 | 1,000 real beats, exact |

The four local loaders rebuilt the archived split and preprocessing fingerprints from their existing mounts. The shape probes used validation examples. M2's corpus is absent locally. Kaggle MCP reported the private `pouyanshaams/tinyfault-datasets` dataset as ready and confirmed it was attached to the completed private CPU validation version 5. The retained v5 validation evidence records the exact mounted path.

### M2 preliminary parity attempt

The existing private CPU notebook was reused for version 6. It received the digest-verified TinyFault source snapshot, the exact zero-update M2 Q1 diagnostic state, the original TFLite export, and the pinned Linux x86-64 reference binary. The validation binding was derived from the verified Week 1 manifest. It covered the frozen 1,000 IDs, including 79 generated-silence examples, and recorded the expected checksums of the selected WAVs, noise recordings, and official list files.

Version 6 was saved as CPU-only, but the save request did not attach its dataset. The job stopped at the mounted split-list assertion before decoding audio or comparing tensors. Automatic approval review rejected the corrected save and run because it would transfer private repository source and model artifacts to Kaggle with internet enabled for pinned dependencies, and review found the exact payload and destination insufficiently authorized. Kaggle still reports version 6 as current. No retry was made through another interface. Real-input M2 preliminary parity remains unverified.

The rejected action was a corrected version of `pouyanshaams/tinyfault-m2-official-cpu-validation-20261210` using the existing private dataset mount. A retry requires explicit approval of that destination and the transfer of the current D2/D3 source, M2 diagnostic state, export, and reference binary, with internet-based installation of pinned packages. This would address only the M2 preliminary check. The shared production runner blocker would still apply.

## Resources

Kaggle MCP authenticated, returned the live quota and saved notebook versions, and retrieved the v6 execution log. Read-only notebook metadata and output listings also worked. It reported **21,521.856 seconds remaining** of weekly GPU quota, or **5 h 58 min 41.856 s**, with zero reserved. The recorded refresh is December 12 at 03:30 Tehran time. GPU usage was identical before and after the CPU attempt. No new accelerator or QAT runtime was allocated or certified.

The historical M1 GPU runtime used Tesla T4, Python 3.13.16 and PyTorch 2.11.0+cu130. The archived M2 GPU runtime used Tesla T4, Python 3.12.12 and PyTorch 2.10.0+cu126. The local audit ran on arm64 macOS with Python 3.12.12 and PyTorch 2.10.0. It had approximately 2.5 GiB free, no CUDA, and its audit process reported MPS unavailable. Historical M4 and M5 MPS records remain intact. The present disk and GPU budgets have not been validated with QAT checkpoint retention and integer evaluation.

For planning scale, an epoch-proportional extrapolation of the Week 1 recorded elapsed times to two QAT profiles gives about 1.25 h M1, 1.15 h M2, 1.92 h M3, 0.17 h M4, and 0.29 h M5 on their **historical** backends. These are FP32-equivalent baselines. They do not measure incremental QAT, integer selection, validation agreement, parity, recovery, backup, or fault-injection overhead. M3 alone entails 83,708,000 validation-window inferences for per-epoch integer selection across ten runs. The available quota cannot be certified for D5 and D6 from the historical rates.

## Campaign state

The ten resolved model/profile recipes were verified against their original FP32 configurations. The planned matrix remains M1 first, then M2–M5, each with seeds 0–4 in Q1 W8/A8 and Q2 W4/A8, with the 600-second checkpoint interval. No production run IDs, quantized checkpoints, or campaign backups were created. Q1/Q2 per-seed metrics, test ledgers, aggregates, quality comparisons, D2 full-validation results, and final D3 parity are pending. There are no new quantitative training outcomes to publish.

The audit's initializer inventory includes the exact source path, best-checkpoint hash, epoch, configuration, split, preprocessing, source and environment identity for every model and seed, plus both resolved QAT configurations. All pre-existing worktree changes and 63 Week 1 publication receipts were preserved. Git remained at `24e72c4` with a clean index. No changes were staged, committed, or pushed.

[Readiness evidence](../results/week2-d5-readiness-20261211/) · [D6 smoke-campaign report](week2-d6-smoke-campaign-report.md)
