# Kaggle migration validation report

**Migration package preparation: PASS. Actual Kaggle CUDA acceptance: NOT RUN.** Kaggle is the selected primary execution platform. Previous Colab notebooks, scripts, reports and evidence are retained unchanged; no new Colab execution is requested. This report and `docs/kaggle-migration.md` describe the active platform workflow.

## Disk gate and preservation

Before project writes, `df -h` reported **273 MiB** available. The fresh actual **120 MiB** write test wrote 125,829,120 random bytes, fsynced, verified complete readback SHA-256 and allocated blocks, and removed only its newly created temporary file: **PASS**. Available space immediately after was 283,852,800 bytes. No additional cache cleanup was performed in this stage. Packaging independently checks storage plus a 16 MiB reserve, streams without a temporary full copy and refuses existing output directories.

All pre-existing repository files, including `.git`, datasets' manifests and previous evidence, were inventoried before implementation (`results/kaggle-migration/preservation-before.json`). Only new files are introduced. Final preservation/source/archive checks are recorded after packaging in `final-validation.json`; no Git staging or commit is part of this task. Raw datasets were read from the existing external directory and never modified/copied/downloaded.

## Installation and execution design

User-reported Kaggle host: **2 × NVIDIA Tesla T4**, **14.56 GB per GPU**, Python **3.13.16**, Torch **2.11.0+cu130**, CUDA **13.0**. These observations are not project execution measurements. Driver version is still unverified in this migration; the notebook records actual nvidia-smi/driver output before acceptance.

The repository's unchanged dependencies take precedence: isolated Python **3.12.12**, Torch **2.10.0** / **CUDA 12.6**, torchvision **0.25.0**, torchaudio **2.10.0**, PyArrow **22.0.0**, existing core/constraints and SciPy **1.16.3**, Librosa **0.11.0**, SoundFile **0.13.1**, WFDB **4.3.0**. The kernel bootstrap installs only uv outside the project environment and records its version. The project interpreter is explicit in every subprocess. All installation commands, return codes, pip check and freeze are logged. No pin changes or acceptance of the preinstalled Torch occurs.

One physical GPU is exposed per process (`CUDA_VISIBLE_DEVICES=0` or `1`); all five actual architectures receive synthetic FP32 forward/backward probes, with no optimizer updates. Both physical GPUs are inventoried. Batch sizes, optimizer/scheduler recipes, seeds, split seed 20261121, architectures and strict FP32/no AMP/autocast/TF32 policies are unchanged. No multi-GPU algorithm or scaling is introduced. M2 remains synthetic-only.

## Actual native dataset validation

The new Kaggle integration functions were executed on native macOS CPU with the existing raw datasets. Every generated split/manifest file matched its original byte count and SHA-256: **16/16 exact matches**. Actual four-sample training batches passed the real models/losses in FP32, with finite losses/gradients and **zero optimizer steps**. M5 used its real training-only weights. Existing integrity and subject/patient/clip separation checks were reused.

| Model / dataset | Train | Validation | Test | Exact manifests | Actual CPU batch |
|---|---:|---:|---:|---|---|
| M1 / CIFAR-10 | 45,000 | 5,000 | 10,000 | PASS | PASS: [4,3,32,32] → [4,10] |
| M3 / ToyCar | 4,000 clips | 1,231 clips | 1,228 clips | PASS | PASS: [4,640] → [4,640] |
| M4 / UCI HAR | 5,899 | 1,453 | 2,947 | PASS | PASS: [4,9,128] → [4,6] |
| M5 / MIT-BIH | 39,330 | 9,709 | 49,692 | PASS | PASS: [4,1,256] → [4,5] |
| M2 / Speech Commands V2 | Pending | Pending | Pending | NOT RUN | Synthetic model remains available; actual pipeline blocked |

ToyCar trains on windows from the normal-only 4,000-clip pool; the table counts source clips, not windows. Dataset class distributions, split/preprocessing fingerprints and probe results are retained in `local-dataset-summary.json` and `local-datasets/M*/dataset-validation.json`. Actual four-file-per-dataset manifests are generated separately under those new output folders. Nothing replaces the original `manifests/phase2/` files.

The source bundle carries only a small hash/count reference (`kaggle/dataset-reference.json`), not the large split lists or raw data. Kaggle reattaches datasets independently and recomputes/checks exact manifests before real-data probes. Missing datasets stay NOT RUN. Archive CRC flags and cross-platform statistics remain part of exact comparison; missing original ToyCar/HAR archive evidence or any numerical/metadata mismatch must fail visibly rather than alter a specification or split.

## Actual checkpoint/resume and export validation

A real M1 CPU diagnostic used 512 training images, frozen batch 128, seed 0, actual model/loss/optimizer/scheduler and one bounded diagnostic epoch: **four optimizer updates**. Evaluation also used training-only samples and was explicitly marked diagnostic.

The uninterrupted reference and an experiment paused at optimizer step 2 and resumed in a separate process finished at epoch 1/global step 4. Model parameters/BN buffers, optimizer, scheduler, sampler, all global RNG states, identity/provenance, position, loss traces and metrics matched exactly: **PASS**. Actual Parquet files were read, completed diagnostic rows verified and scientific aggregation returned an empty cohort: **PASS**. A complete paused checkpoint tree was preserved before resuming; the existing checkpoint format was reused unchanged.

Private DataLoader RNG exact equality is **FAIL — known deferred exception**. Advancing the baseline private generator by exactly one iterator base-seed draw reproduces the resumed state. This was documented, not patched. Other equality checks pass. Native Torch CUDA RNG lists were empty: equality of those lists is **not CUDA RNG verification**.

The actual diagnostic artifacts were exported as a verified **30-file** archive, reconstructed in a new output tree with every hash checked, then the preserved paused checkpoint resumed in another process. Comparison with the original baseline again passed, including diagnostic Parquet exclusion. This proves native artifact transport/resume mechanics, not actual Kaggle saved-version persistence. Evidence: `portable-restore-validation.json`; original/paused/resumed/restored artifacts and logs remain under the new migration output directory.

The Kaggle notebook uses the same helpers and version-1 serializer. Its CUDA round-trip checks a new model, initial optimizer/scheduler, sampler/generator, provenance, all RNG streams and next draws, tensor finiteness and placement. Its bounded real-M1 run separately checks nonempty optimizer state after actual diagnostic updates. Optional restoration of the user's own previously saved Kaggle output is hash-verified before loading. Strict resume identity is preserved, including source/environment/dataset/device/topology; a changed Kaggle environment fails rather than bypassing identity.

## Tests, notebook and source transfer

- **89 tests passed; zero failures, errors or skips; 8.805 seconds** (`native-tests.log`). This includes the previous 80 tests and nine new migration tests for hashing/extra files/path guards, low-disk refusal, export/restore corruption and overwrite refusal, evidence retention, CPU rejection as CUDA, manifest references and unexecuted notebook code syntax.
- The focused nine-test suite passed again after final notebook edits. Every code cell parses; notebook execution counts/outputs remain empty. Formal nbformat-library validation was NOT RUN because that optional package is not installed; no dependency was added for it.
- The Kaggle notebook's actual source extraction/hash-validation cell was executed locally against a candidate source-only package: **PASS**. Evidence: `notebook-transfer-validation.json`. All archive entries were source files under the expected prefix, and every included file matched the manifest.
- The final deployment archive is generated **after this report is finalized**, under `results/kaggle-migration/source-transfer/`; its manifest/checksums are authoritative. `package-validation/` is retained as a test snapshot, not the deployment artifact. Final extraction, current-source equality, per-file archive checks and preservation results are recorded in `final-validation.json`.
- Local PyArrow reported sandbox-limited sysctl cache-query warnings; actual Parquet operations, comparisons and all tests passed. No warning is represented as successful GPU execution.

## Acceptance status

| Criterion | Status |
|---|---|
| Fresh 120 MiB allocated write/readback test | PASS |
| Source-only packager and executed notebook source-verification cell | PASS locally |
| Native four dataset integrations / 16 exact manifests / real FP32 batches | PASS |
| Native real-M1 separate-process interruption/resume core states | PASS |
| Private loader RNG exact equality | FAIL — known, separately deferred one-draw exception |
| Native checkpoint export/hash reconstruction and resume | PASS |
| Complete native unit suite | PASS — 89 tests, 0 failures/errors/skips |
| Actual Kaggle source-copy integrity | NOT RUN |
| Frozen Kaggle Python/package installation and pip check | NOT RUN |
| Actual two-T4 inventory, driver and CUDA availability | NOT RUN — host hardware/version observations supplied by user |
| Actual CUDA 12.6/Torch 2.10.0 environment | NOT RUN |
| Strict CUDA FP32, disabled AMP/autocast/TF32 | NOT RUN |
| M1 / M2 / M3 / M4 / M5 synthetic CUDA forward/backward | NOT RUN for each model |
| M1 / M3 / M4 / M5 actual Kaggle dataset/CUDA integration | NOT RUN for each model |
| CUDA checkpoint round-trip and nonempty CUDA RNG restore | NOT RUN |
| CUDA separate-process M1 pause/resume | NOT RUN |
| Actual Kaggle full test suite | NOT RUN |
| Actual saved-output cross-session restoration | NOT RUN |
| Scientific training, benchmark quality and Phase 5 | NOT RUN — unauthorized |
| Phase 2 | OPEN — Speech Commands V2 pending |

## New files and remaining blockers

New files only:

- `kaggle/tinyfault_kaggle_preflight.ipynb`
- `kaggle/dataset-reference.json`
- `scripts/kaggle_transfer.py`
- `scripts/kaggle_preflight.py`
- `scripts/kaggle_diagnostic.py`
- `scripts/kaggle_export.py`
- `tests/test_kaggle.py`
- `docs/kaggle-migration.md`
- `docs/kaggle-migration-report.md`

Generated evidence is isolated under `results/kaggle-migration/`. Existing source, frozen specifications, requirements/configurations, original manifests, Git history/index and all previous Colab/CPU evidence are preserved. No Docker rebuild, cloud provisioning, dataset download, full training, quantization or fault injection occurred.

The user must attach the new source/checksum input and matching existing raw datasets, enable Kaggle GPU/Internet and execute the notebook. Exact dependency installation, driver compatibility, real CUDA checks and saved-output persistence remain unverified until that execution. No live Kaggle session was accessed by this agent. Keep overall GPU acceptance open; retain actual errors rather than substituting Kaggle's preinstalled environment. Full reference training still requires separate explicit authorization.
