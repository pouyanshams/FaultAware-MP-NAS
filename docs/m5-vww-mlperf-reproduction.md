# Proposed M5 · MLPerf Tiny Visual Wake Words

**BLOCKED before production.** The pinned MLCommons model, training entry point and TFLite exporter ran locally on CPU. All 1,000 official `vww01` evaluation IDs join to gradient-training photographs. The final-epoch checkpoint policy is now confirmed and matches upstream. The audit could not authenticate the original indexed binary frames or establish an upstream-designated independent VWW holdout for retraining. All five production slots remain unstarted. [Follow-up report](m5-vww-mlperf-final-report.md) · [Follow-up split audit](../results/m5-vww-mlperf/splits/split_audit.json)

## Official source and actual recipe

MLCommons `master` was pinned at `4addd0fa08d216e20637637874e084895f289da4`. Source bytes were verified against their Git blob IDs and hashed with SHA-256. The reproduction manifest lists all retained source files and records the unregistered M5 candidate. [Reproduction manifest](../results/m5-vww-mlperf/reproduction_manifest.json) · [Repository rules and license hashes](../results/m5-vww-mlperf/upstream-policy-files.json)

| Upstream component | Role |
|---|---|
| `benchmark/training/visual_wake_words/vww_model.py` | Instantiates the MobileNetV1 variant, width multiplier 0.25, 96 × 96 × 3 input, 2 softmax outputs and 221,794 parameters. |
| `benchmark/training/visual_wake_words/download_and_train_vww.sh` | Downloads the preprocessed Silicon Labs COCO 2014 archive, extracts it, and invokes training and conversion. The commented annotation parser is outside the active recipe. |
| `benchmark/training/visual_wake_words/train_vww.py` | Loads directory images with Keras, assigns alphabetical class indices `non_person=0` and `person=1`, rescales by 1/255, then trains and validates. |
| `benchmark/training/visual_wake_words/convert_vww.py` | Exports FP32 and full INT8 TFLite from the HDF5 checkpoint. Its representative generator scans up to 11 entries from the person directory. |
| `benchmark/training/visual_wake_words/generate_y_labels.py` | Lists binary frames and class IDs. It expects frames produced beforehand. Its comment points to the Silicon Labs dataset-builder reference. |
| `benchmark/runner/main.py`, `tests_accuracy.yaml` and `benchmark/evaluation/datasets/vww01/y_labels.csv` | Define the accuracy runner, device inference requests, official IDs and Top-1 calculation. The unmodified scorer function passed a 3/4 synthetic classification check. |

| Training setting | Value read from the pinned implementation |
|---|---|
| Batch size | 32. The local assignment of 50 is unused. |
| Stages | 20 epochs at 0.001, 10 at 0.0005, 20 at 0.00025. Each stage recompiles with a fresh Adam optimizer. |
| Objective | Categorical cross-entropy and categorical accuracy. |
| Loader | RGB 96 × 96 directory images, 10% validation per class. Both generators use the same augmentation configuration. |
| Augmentation | Rotation ±10°, translations up to 5%, zoom ±10%, horizontal flips. |
| Selection and seeding | Upstream saves the weights after all 50 epochs. The entry point defines neither a best-validation policy nor a seed. |

The closed-division quality target is 80% Top-1. The requested 85% threshold is a local stretch goal. MLCommons’ closed-division rules use provided weights. The proposed five-seed retraining is an independent reproduction study. [MLCommons benchmark specification](https://github.com/mlcommons/tiny/blob/4addd0fa08d216e20637637874e084895f289da4/benchmark/README.md) · [MLPerf Tiny rules](https://github.com/mlcommons/tiny/blob/4addd0fa08d216e20637637874e084895f289da4/benchmark/MLPerfTiny_Rules.adoc)

## Dataset and holdout check

The active downloader's Silicon Labs URL returned HTTP 403 to a header request. The downloaded mirror matched the independent published SHA-256 `f8746b9e44f8a7a4293f73be9ba6e8da9239fe69798d42364aae62b915cfab58`. The Silicon Labs script does not publish an expected hash. The archive, validated JPEG inventory and per-image hashes are retained. The audit streamed 109,619 RGB JPEGs and kept only a 96-image training-only fixture extracted on disk. [Mirror lock](https://github.com/retroSoC/retroSoC/blob/main/dependencies/dependencies.lock.json) · [Per-image inventory](../results/m5-vww-mlperf/archive-images.csv)

| Set | No Person | Person | Total | Official evaluation IDs present |
|---|---:|---:|---:|---:|
| COCO 2014 training archive | 56,479 | 53,140 | 109,619 | 1,000 |
| Official directory training slice | 50,832 | 47,826 | 98,658 | **1,000** |
| Official directory validation slice | 5,647 | 5,314 | 10,961 | 0 |
| Published `vww01` evaluation manifest | 500 | 500 | 1,000 | 1,000 |

All 1,000 `vww01` index IDs match COCO 2014 archive images with matching class labels. The installed generator sorts and slices per class. The official index refers to binary RGB frames and their payload hashes remain unverified. No held-out model predictions were generated.

The inactive follow-up candidate excludes the 1,000 indexed archive photographs and assigns all detected duplicate groups together. It contains 97,758 training and 10,861 validation rows. The split files reproduced byte-for-byte on a second pass. Its prospective test set remains unverified. [Quarantined split inventories](../results/m5-vww-mlperf/splits/) · [Original preflight report](../results/m5-vww-mlperf/history/upstream-preflight/docs/m5-vww-mlperf-reproduction.md)

## Apple Silicon smoke test

| Check | Result |
|---|---|
| Runtime | Python 3.12.12, TensorFlow 2.20.0, isolated `tf-keras==2.20.1`, three intra-op CPU threads and one inter-op thread |
| Compatibility | Keras 3 rejected the official `DepthwiseConv2D` keyword arguments. With `TF_USE_LEGACY_KERAS=1` the original source instantiated unchanged. The legacy layer reports default Glorot Uniform and no regularizer on its depthwise kernel. |
| Data and training | 96 verified archive images with evaluation IDs excluded. Upstream loader created 88 training and 8 validation examples. All three stages completed one optimizer step and validation. |
| Loss and checkpoint | Finite losses and weight updates in all three stages. Upstream HDF5 save reloaded with bit-identical predictions on the same smoke validation tensor. |
| Time and memory | 14.05 s including graph setup, training and validation. Training and reload stage high-water RSS 897 MiB. Process high-water RSS including export 1,369 MiB. |
| Inference | 1.89 ms mean, 1.81 ms median and 2.45 ms p95, 100 warm batch-one TensorFlow calls on the smoke checkpoint. |
| TFLite smoke export | 858,168 bytes FP32 and 301,952 bytes INT8. FP32 exactly matched the Keras scores on the smoke tensor. The INT8 interpreter allocated and executed with int8 input/output. |
| Published reference size | 333,288 bytes INT8 (325.48 KiB), 866,284 bytes FP32. Both matched upstream MD5 files and have local SHA-256 receipts. |

The smoke-only adapter caps each upstream fit call at one update. It verifies runtime behavior without rewriting the architecture, data pipeline or training loop. The latency and resource measurements describe the smoke checkpoint and export process. [Smoke receipt](../results/m5-vww-mlperf/smoke-receipt.json) · [Export receipt](../results/m5-vww-mlperf/smoke-export.json)

The local Python environment was created with `uv --no-cache venv --system-site-packages --python "$HOME/miniconda3/envs/mlenv/bin/python"`. The isolated environment received only `tf-keras==2.20.1` with dependencies disabled. The smoke entry point is [smoke.py](../results/m5-vww-mlperf/smoke.py), invoked with `TF_USE_LEGACY_KERAS=1` and `CUDA_VISIBLE_DEVICES=""` from the repository root. To replay in a fresh experiment directory, retain the pinned source tree and archive layout. [Source retrieval](../results/m5-vww-mlperf/fetch_upstream.py) · [Dataset audit entry point](../results/m5-vww-mlperf/audit_dataset.py)

## Five-seed disposition

| Seeds | Completed | Training accuracy | Validation accuracy | Held-out Top-1 | Targets |
|---|---:|---|---|---|---|
| 0, 1, 2, 3, 4 | 0/5 | Unmeasured | Unmeasured | Unmeasured | 80% and 85% unassessed |

Production measurements remain empty. The experiment manifest tracks the VWW candidate pending successful verification. [Week 1 results](week1-results.md) · [MIT-BIH research archive](m5-mfcnn-model6-exact-reproduction.md)

[Summary](../results/m5-vww-mlperf/summary.json) · [Five-seed CSV](../results/m5-vww-mlperf/per_seed_metrics.csv) · [Checkpoint inventory](../results/m5-vww-mlperf/checkpoints/) · [Confusion matrix status](../results/m5-vww-mlperf/confusion_matrices/) · [Manifest](../results/m5-vww-mlperf/reproduction_manifest.json) · [SHA-256 verification](../results/m5-vww-mlperf/SHA256SUMS.txt)
