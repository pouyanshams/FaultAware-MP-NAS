# M1 ResNet8 on CIFAR-10

The completed five-seed TinyFault M1 campaign achieved **89.456% mean validation accuracy** and **88.890% mean test accuracy**. The validation mean exceeded the frozen 85% target, and the validation sample standard deviation was below 0.01 in accuracy units.

## Results

| Seed | Best validation epoch | Validation top-1 | Test top-1 | Recorded training time |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 194 | 89.62% | 89.06% | 2,921.27 s |
| 1 | 192 | 89.32% | 88.68% | 3,007.89 s |
| 2 | 199 | 89.90% | 89.21% | 3,014.58 s |
| 3 | 199 | 89.50% | 88.93% | 3,015.96 s |
| 4 | 200 | 88.94% | 88.57% | 3,012.85 s |
| **Five-seed mean** | | **89.456%** | **88.890%** | |

| Statistic | Validation | Test |
| --- | ---: | ---: |
| Sample standard deviation | 0.3573 percentage points | 0.2643 percentage points |
| Sample variance on the 0–1 accuracy scale | 0.000012768 | 0.000006985 |

The original project aggregator reproduced the summary from the five completed Parquet records with sample statistics (`ddof=1`). Each seed completed 200 epochs and 70,400 optimizer steps. The engine selected the checkpoint by validation accuracy and recorded one completed test ledger per seed. The training times are engine counters and exclude notebook setup and time between sessions.

## Protocol and provenance

The workflow entry point is the [dedicated M1 Kaggle notebook](../../kaggle/tinyfault_m1_cifar10_training.ipynb). The recipe follows the [frozen Phase 0 specification](../../docs/phase0-spec-v1.md), [Week 1 plan](../../docs/week1-plan.md), and [M1 configuration](../../configs/m1_resnet8.yaml).

- **Model and training.** TinyFault `phase0-v1.0.0`, ResNet8 with 77,946 trainable parameters. The frozen M1 run used batch size 128, cross-entropy with zero label smoothing, SGD at initial learning rate 0.1 with momentum 0.9 and kernel-only weight decay 0.0005, and a 200-epoch cosine schedule with `eta_min=0`.
- **Data.** Official CIFAR-10 Python batches, with 45,000 train, 5,000 validation, and 10,000 test images. The validation split was stratified with split seed `20261121`. Normalization statistics came from the training split, and augmentation was train-only in the campaign.
- **Runtime.** Kaggle Linux x86_64, Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, cuDNN 92700, NVIDIA driver 580.178.04. Two Tesla T4 devices were visible. Each run used one device, `cuda:0`, with deterministic FP32 and AMP, autocast, and TF32 disabled.
- **Source.** The verified Kaggle snapshot recorded Git base `81a25f5ca2a9f07e2e7089a3ea9ba7d1c3abe393` with `git_dirty=true`. Its verified source contents are identified by both fingerprints below.

| Fingerprint | SHA-256 |
| --- | --- |
| Source manifest | `8aae7df2c3376d972707d81e622325aab4a37d4e0a52bcc30dc0e16042889105` |
| Training engine source identity | `0b48efdf65ef959dc0d9a03ada9750b354eaadc377832506d8ddf5d2c989ccc1` |
| Frozen scientific configuration | `297dffed73b7a50f6e321564c71a9da07185b860907a0b2751ada670300a1ad4` |
| Resolved configuration | `4a752192b138bdafcfe96eed2514260624b6f3ad9a9afb3464ccfac40f6f7f82` |
| CIFAR-10 input manifest | `8e1ff340994fc51bea154b50e11179e6b5f145c967931ff053cc4329e2ee0fa4` |
| CIFAR-10 split | `64c96807f91ee6941ed643718b834a549641f00fe2c6a1e07dc4df00703a2bd7` |
| CIFAR-10 preprocessing | `5cb160276ab97ada8c1edf9547bbb434e192ed413bf5dcb82a00c251b84150e2` |

## Checkpoint and archive verification

The engine checkpoint interval was 600 seconds. The production logs record 24 periodic checkpoints across the cohort, plus a pause and resume for seed 0. The bounded GPU sanity check reproduced its loss trace and preserved its model, optimizer, scheduler, sampler, and global RNG state across resume. The private DataLoader RNG differed by the known extra iterator draw. The production archive was checked locally by byte count and SHA-256, including both checkpoint files for every seed. The local verification read the recorded metrics and checkpoint metadata.

The complete Kaggle evidence archive is `tinyfault-m1-20261206T165833Z-f7c7994a.tar.gz` (15,621,583 bytes), with receipt `tinyfault-m1-20261206T165833Z-f7c7994a.json`. Its SHA-256 is `91bcc7a5fd98e329d737638080f862f5eb2f35901022fee8e91418f0164eb8fa`. All 82 indexed regular files passed size and SHA-256 checks. The archive also includes its internal file index. The archive and receipt are intended as assets for the [M1 CIFAR-10 v1.0.0 release](https://github.com/pouyanshams/FaultAware-MP-NAS/releases/tag/m1-cifar10-v1.0.0).

## Files in this directory

| File | Content |
| --- | --- |
| [aggregate-results.json](aggregate-results.json) | Experiment summary with the complete five-seed aggregate, per-seed metrics, checkpoint fingerprints, and test ledger records |
| [experiments.parquet](experiments.parquet) | The five production tracker rows |
| [final-experiment-report.json](final-experiment-report.json) | Experiment summary with runtime, source, and output metadata |
| [campaign-config.json](campaign-config.json) | Verified campaign identity and seed plan |
| [resolved-config.json](resolved-config.json) | Full configuration used by the training engine |
| [environment.json](provenance/environment.json) and [gpu-runtime.json](provenance/gpu-runtime.json) | Package versions, T4 hardware, driver, and precision settings |
| [source-integrity.json](provenance/source-integrity.json) and [source-manifest.json](provenance/source-manifest.json) | Source snapshot verification and its per-file manifest |
| [cifar10-integrity.json](provenance/cifar10-integrity.json) and [dataset-mount.json](provenance/dataset-mount.json) | Mounted dataset and official batch verification |
| [configuration.json](provenance/configuration.json), [dataloader.json](provenance/dataloader.json), and [dependency-compatibility.json](provenance/dependency-compatibility.json) | Configuration hashes, split and preprocessing fingerprints, and dependency checks |

The release archive includes the full checkpoints, training logs, and diagnostic evidence. Preserve the archive with its SHA-256 receipt when downloading it.

## Restore and inspect the artifacts

1. Download the archive and receipt from the release. Run the following check in the download directory. It must report `OK`.

   ```sh
   printf '%s  %s\n' \
     '91bcc7a5fd98e329d737638080f862f5eb2f35901022fee8e91418f0164eb8fa' \
     'tinyfault-m1-20261206T165833Z-f7c7994a.tar.gz' | shasum -a 256 -c -
   ```

2. Extract the verified archive into a new directory outside the checkout. Compare file sizes and hashes with `m1-export-manifest.json`. Inspect `metrics/experiment-summary.json` and `metrics/experiments.parquet` for results. Each production seed has a validation-selected `best.pt` and a resumable `last.pt` under `checkpoints/<run_id>/`.

   ```sh
   restore_dir=$(mktemp -d)
   tar -xzf tinyfault-m1-20261206T165833Z-f7c7994a.tar.gz -C "$restore_dir"
   ```

3. For notebook restore on a matching Kaggle runtime, attach the verified source and CIFAR-10 inputs and make the downloaded archive available as an input. Run Sections 01–12 of the dedicated notebook. In a fresh campaign output tree, set `RESTORE_ARCHIVE` to its mounted path and `RESTORE_ARCHIVE_SHA256` to the digest above. Section 13 verifies the archive and campaign identity before restoring. Its normal two-part confirmation is required, and the engine reconciles these completed rows without re-evaluating the test set. Sections 14–15 inspect and export the restored state. Open only trusted checkpoints because the serialized RNG state uses Python pickle.

## Interpretation and limitations

Validation accuracy measures the checkpoints selected on the validation split. Test accuracy measures those same checkpoints on the official test split. The five runs share one fixed data split and differ by training seed. The sample standard deviations quantify between-seed variation for this setup. Cross-hardware or cross-version numerical reproducibility was outside this experiment. The release verifies and preserves the recorded M1 run, including its known private DataLoader RNG resume discrepancy. These results support the M1 FP32 reference baseline. Fault injection, quantization, and the other four model campaigns remain separate experiments.
