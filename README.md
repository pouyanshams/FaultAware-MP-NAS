# TinyFault — FP32 reference models for fault-aware research

TinyFault builds small FP32 reference models for studying how memory faults affect neural networks on microcontrollers. These baselines provide a controlled starting point for subsequent layer-sensitivity and mixed-precision research. The research protocol is defined by the [Week 1 plan](docs/week1-plan.md) and the [frozen Phase 0 specification](docs/phase0-spec-v1.md). Open scientific questions are listed in [specification issues](docs/specification-issues.md).

The pipeline validates raw-data checksums and frozen splits, instantiates the configured reference model, trains deterministically in FP32, selects the best validation checkpoint, evaluates that checkpoint once on the test set, and aggregates comparable seeds from Parquet records.

| Phase | Current evidence |
|---|---|
| Phase 1 / 1B | FP32, logging, and checkpoint infrastructure implemented. ARM64 CPU acceptance passed. The separate Docker CUDA 12.6 acceptance workflow remains unverified. [Report](docs/phase1-report.md) |
| Phase 2 | Real loaders validated for CIFAR-10, ToyCar, UCI HAR, and MIT-BIH. The real Speech Commands V2 loader remains open. [Report](docs/phase2-report.md) · [Canonical manifests](manifests/phase2/) |
| Phase 3 | All five reference architectures passed native architecture and numerical checks. [Report](docs/phase3-report.md) |
| Phase 4 | Bounded repeatability and resume evidence retained. The dedicated Kaggle M1 campaign subsequently completed on Tesla T4 hardware. [Report](docs/phase4-report.md) · [Kaggle migration](docs/kaggle-migration-report.md) |

## Completed M1 CIFAR-10 experiment

The M1 ResNet8 campaign completed all five seeds (0–4) on NVIDIA Tesla T4 hardware, with 200 epochs per seed, batch size 128, and strict FP32. Mean best-checkpoint validation accuracy was **89.456%**, with a sample standard deviation of **0.3573 percentage points**. Mean test accuracy was **88.890%**, with a sample standard deviation of **0.2643 percentage points**. The validation standard deviation met the frozen threshold of 0.01 in accuracy units.

The [M1 results and restoration guide](results/M1-CIFAR10/README.md) includes the verified per-seed records, aggregate metrics, and provenance. The full archive is designated for the [M1 CIFAR-10 GitHub Release](https://github.com/pouyanshams/FaultAware-MP-NAS/releases/tag/m1-cifar10-v1.0.0).

## Kaggle GPU workflow

Open the [dedicated M1 notebook](kaggle/tinyfault_m1_cifar10_training.ipynb), attach `pouyanshaams/tinyfault-datasets` and `pouyanshaams/tinyfault-kaggle-source`, and select GPU T4 ×2. Run Sections 01–12 to verify the input fingerprints, runtime, and bounded diagnostics. Section 13 requires setting `RUN_M1_TRAINING = True` and entering `TRAIN M1 CIFAR10 SEEDS 0-4`. One T4 runs each seed sequentially. Sections 14–15 inspect metrics and export resumable evidence before temporary Kaggle storage is reclaimed. The [Kaggle preflight notebook](kaggle/tinyfault_kaggle_preflight.ipynb) is available for bounded workflow verification.

## Environment setup

The supported pinned interpreter is **Python 3.12.12**. Use an isolated environment; do not install into a system or unrelated research environment. The earlier native host run (48 passing, three PyArrow skips) is historical. The later Docker environment has PyArrow 22.0.0 and passed 51/51 tests without skips; the report distinguishes both runs.

### Docker Phase 1B (preferred ARM64 CPU path)

The successful run is already retained in `results/docker-phase1b`; do not rerun it over existing smoke artifacts. For a future independent verification, preserve the existing evidence first and run from the exact checkout using a terminal with Docker Desktop socket access:

```bash
cd /Users/pouyanshams/Desktop/tinyfault
python3 scripts/docker_phase1b.py --device cpu
```

This workflow checks the scientific document hashes, actual Git HEAD, cached `python:3.12.12-slim` RepoDigest and ARM64 architecture before building `Dockerfile.cpu`. The required base digest is `sha256:f3fa41d74a768c2fce8016b98c191ae8c1bacd8f1152870a3f9f87d350920b7c`. The Dockerfile defaults to that digest; the workflow verifies the downloaded tag against it and supplies the cached tag with `--pull=false`. BuildKit can still request registry metadata; a 403 is an explicit build failure, never permission to substitute a base or dependency version.

The image keeps Python 3.12.12, pip 25.3 and all existing scientific pins, including **PyArrow 22.0.0**, and installs official PyTorch CPU wheels. `compose.yaml` binds this checkout read-only at `/app`, with outputs at `results/docker-phase1b` mounted as `/output`. The CPU image does not install Git or run apt-get. The host workflow supplies its actual Git SHA and dirty status through build arguments, image labels and environment variables; runtime source SHA-256 is computed from the executed checkout. Ordinary local execution retains the Git fallback. No data loaders, datasets or reference training are added.

After a successful build, the workflow records `pip check`, a full installed freeze, image inspection and environment metadata, executes every existing test and strict CPU verification, and runs an uninterrupted synthetic baseline plus one-step pause and resume in separate disposable containers. It checks Parquet magic/status, saved sampler position, non-null actual Git SHA, exclusion from benchmark aggregation and exact final model/optimizer/scheduler/sampler equality. The existing suite also exercises an actual SIGTERM. Each command, output and exit code is retained under `results/docker-phase1b`; any failure stops the workflow with `passed=false`. Archive that output directory before a fresh run if smoke artifacts already exist.

The Docker recipes pin the Python base and scientific packages; they are not a complete hash-locked offline distribution. Retain the resulting image ID, image archive if needed, freeze and OS package inventory (`/opt/tinyfault-installed-freeze.txt`, `/opt/tinyfault-dpkg.txt`) for long-term reproduction. The verified local CPU image has no registry RepoDigest; its actual image ID is recorded in the report. Standalone CPU image runs inherit build-time Git metadata; bind-mounted source must still match that metadata. Builds invoked outside the host workflow must supply the Git build arguments to retain nonempty provenance. The existing source fingerprint does not cover scripts, tests or Docker definitions; its scope is documented in the audit.

**Audited CPU outcome, 4 December 2026:** all 21 recorded commands exit 0; CPU image `sha256:b8e7107a013b66f04d64bac84decbdbd991b46e9852220ff8f367afca80fce8f` is Linux/arm64. Both unittest and strict verification pass 51/51 with no skips, including all three real Parquet integration tests. Model/optimizer/scheduler/sampler and global training RNG states match in the existing final checkpoints. Private `loader_rng` differs by one extra DataLoader base-seed draw, outside the existing equality assertions. Live Docker re-inspection by the audit task remains socket-denied; original successful build/inspection logs are retained in the [evidence snapshot](docs/phase1b-cpu-acceptance.json). `pip freeze` exits 0 but warns that editable-source Git discovery is unavailable; pinned versions are still recorded. The [earlier command log](docs/phase1b-command-log.txt) is historical evidence of a separate blocked attempt. The root `phase1-report.md` is a retained historical snapshot. `docs/phase1-report.md` is authoritative for Phase 1.

### Cloud NVIDIA Docker path (pending; never build on this Mac)

On the intended Linux x86_64 NVIDIA host, with a compatible CUDA 12.6 driver, NVIDIA Container Toolkit, Docker Compose GPU support, a checkout and persistent project storage:

```bash
# Cloud host only: ensure its amd64 Python base is present and matches the digest.
docker pull python:3.12.12-slim@sha256:f3fa41d74a768c2fce8016b98c191ae8c1bacd8f1152870a3f9f87d350920b7c
python3 scripts/docker_phase1b.py --device cuda
```

`Dockerfile.gpu` targets Linux amd64 and the existing `requirements/cloud-cu126.txt` pins. CUDA/cuDNN libraries come from the official cu126 wheels; the cloud supplies the NVIDIA driver. Compose’s `gpu` profile requests all GPUs. The workflow refuses CUDA verification on macOS, captures host/container `nvidia-smi`, then requires actual CUDA FP32 execution and Parquet-backed synthetic resume. Its success would verify that host only; Phase 1 acceptance must remain open until the required cloud evidence is reviewed. Neither GPU build nor execution was attempted here.

### Alternative native environments

With Conda installed, run from this repository's root:

```bash
conda env create -f environment.yml
conda activate tinyfault
python -m pip install pip==25.3 setuptools==80.9.0 wheel==0.45.1
```

**Apple Silicon / macOS CPU:**

```bash
python -m pip install -r requirements/local.txt
python -m pip install --no-deps --no-build-isolation -e .
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/preflight.py --device cpu
```

**Linux CPU:** use the official CPU wheels to avoid installing a GPU runtime:

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cpu -c requirements/constraints.txt
python -m pip install -r requirements/core.txt
python -m pip install --no-deps --no-build-isolation -e .
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/preflight.py --device cpu
```

**Cloud NVIDIA GPU, Linux x86_64:** use a persistent project directory/volume and a host whose NVIDIA driver supports the official CUDA 12.6 wheel. The commands below are a setup recipe; GPU compatibility has not been verified in this task.

```bash
conda env create -f environment.yml
conda activate tinyfault
python -m pip install pip==25.3 setuptools==80.9.0 wheel==0.45.1
python -m pip install -r requirements/cloud-cu126.txt
python -m pip install -r requirements/core.txt
python -m pip install --no-deps --no-build-isolation -e .
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
nvidia-smi
python scripts/preflight.py --device cuda
python scripts/verify_phase1.py --device cuda
python scripts/capture_environment.py --output results/environment.json
python -m pip freeze --all > results/installed-freeze.txt
```

For stronger long-term reproduction, retain the installed wheel files, their hashes, Python build, driver/container identity and freeze file on the same persistent volume. CUDA vendor dependencies are selected by the exact official wheel; this repository does not pretend one cross-platform hash lock has been resolved and tested. MPS training is not enabled or verified.

Optional loader packages are pinned in `requirements/data-phase2.txt`. They supply the audio and ECG dependencies for the native ToyCar and MIT-BIH loaders. The dedicated Kaggle M1 workflow validates only its own dependencies. Optional lint tooling is in `requirements/dev.txt`.

Version pairing and precision guidance are based on the [official PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/), [reproducibility guidance](https://docs.pytorch.org/docs/2.10/notes/randomness.html), and [CUDA semantics](https://docs.pytorch.org/docs/2.10/notes/cuda.html).

## Configuration and scientific contract

Each model YAML extends `configs/_base.yaml`. Every resolved config contains the dataset version, split policy, full preprocessing specification, architecture parameters, expected counts, training recipe, evaluation rule and infrastructure controls.

| Config | Model | Dataset | Epochs | Batch | Main validation metric |
|---|---|---|---:|---:|---|
| `configs/m1_resnet8.yaml` | ResNet-8, width 16 | CIFAR-10 | 200 | 128 | accuracy |
| `configs/m2_dscnn.yaml` | DS-CNN | Speech Commands V2 (loader pending) | 36 | 100 | accuracy |
| `configs/m3_autoencoder.yaml` | shared FC AutoEncoder | ToyCar | 100 | 512 | mean per-machine ROC-AUC |
| `configs/m4_har_cnn.yaml` | HAR 1D CNN | UCI HAR | 100 | 64 | six-class Macro-F1 |
| `configs/m5_mitbih_cnn.yaml` | MIT-BIH 1D CNN | MIT-BIH Arrhythmia | 60 | 256 | N/S/V/F Macro-F1 |

```bash
python train.py --config configs/m1_resnet8.yaml --seed 0 --dry-run
python train.py --config configs/m2_dscnn.yaml --seed-protocol three --dry-run
```

Dry runs validate source-document checksums, inheritance, scientific fingerprints and the strict FP32 policy. They create no experiment or checkpoint. Duplicate YAML keys and cyclic inheritance are errors. Editing an architecture, frontend or recipe without a protocol revision is rejected. Runtime `--device` and `--output-root` do not alter the scientific recipe.

Split seed **20261121** is independent of training seeds. Split ordering is SHA-256 based and never consumes training RNG streams. The default training protocol is **0–4**; `--seed-protocol three` selects **0–2** as an explicitly separate reduced-resource protocol. Omitting `--seed` requests all seeds in the selected protocol sequentially. Selecting seed 3 or 4 in the three-seed protocol is an error.

## Production CLI

The CLI builds the configured real dataset and model and passes them to the shared training and evaluation engine. Supply a read-only raw-data root outside the checkout with `--data-root` or `TINYFAULT_DATA_ROOT`. Supported real datasets are CIFAR-10, ToyCar, UCI HAR, and MIT-BIH. Speech Commands V2 has a frozen configuration and DS-CNN implementation, with real-data training blocked on its loader. Use `--dry-run` to verify a configuration without creating training artifacts.

## Explicit synthetic smoke test

After PyArrow is installed, this command exercises the infrastructure with a tiny linear/dropout fixture, **not ResNet-8**, for two synthetic epochs:

```bash
python train.py --config configs/m1_resnet8.yaml --seed 0 --device cpu --smoke-test --output-root /tmp/tinyfault-smoke
```

The declared M1 scientific config remains unchanged; metadata separately records `is_synthetic=true` and `effective_epochs=2`. Synthetic rows are always excluded from benchmark aggregation. No synthetic smoke result is presented as model quality. Only the M1 config is accepted for this fixture to avoid falsely exercising task-specific reconstruction/heartbeat pipelines.

For a safe interruption/resume exercise, use a persistent output root (replace the checkpoint path with the actual run ID printed by the first command):

```bash
python train.py --config configs/m1_resnet8.yaml --seed 0 --device cpu --smoke-test --stop-after-steps 1 --output-root /tmp/tinyfault-resume
python train.py --config configs/m1_resnet8.yaml --seed 0 --device cpu --smoke-test --resume /tmp/tinyfault-resume/checkpoints/ACTUAL_RUN_ID/last.pt --output-root /tmp/tinyfault-resume
```

On the cloud verification host, use `--device cuda` and a persistent mounted path in both commands. This is a small synthetic infrastructure exercise, not authorization to start the 25 reference runs. The CLI restricts `--stop-after-steps` to synthetic mode. Separately, Phase 4 uses the engine’s explicit bounded diagnostic mode for real-data checks excluded from benchmark aggregation.

## Checkpoint and resume semantics

Each run owns `checkpoints/<run_id>/last.pt` and `best.pt`. Saves are temporary-file-plus-atomic-replace on the same filesystem; the prior checkpoint survives a failed write. A session lock prevents concurrent writers to the same run.

A checkpoint contains model state, optimizer, scheduler, full resolved config, actual Git HEAD (nullable only if no commit exists), source digest, environment identity, seed/protocol, completed-epoch count, global step, best metric/epoch, Python RNG, NumPy RNG, Torch CPU/CUDA RNG states, DataLoader generator state and sampler position. **Epoch is the number of completed epochs; sampler cursor counts completed optimizer updates in the current epoch.** Gradient tensors are not needed because the next batch starts with zero_grad.

The 600-second monotonic timer is checked at completed optimizer boundaries; best/epoch/end/pause checkpoints are additional. SIGINT/SIGTERM request a safe stop after the current update. A hard kill restores the previous periodic checkpoint. Exact resume requires the same code, device, environment and data identity and currently requires `num_workers=0`. The last singleton batch is merged into its predecessor; samples are not silently dropped.

Resume only from that run's `last.pt`; `best.pt` is a validation-selected model, not an accepted resume shortcut. Mismatched configuration, seed/protocol, sampler shape, source or environment is an error. Existing completed runs reconcile their tracking row without evaluating test again.

Checkpoints contain Python/NumPy RNG state and use `torch.load(..., weights_only=False)`. **Load only trusted local checkpoints.** This is not a loader for arbitrary pretrained files from the internet.

## Logging and experiment tracking

- JSONL events: `logs/<run_id>/events.jsonl` with timestamps, step loss, epoch validation, checkpoint, pause and failure events.
- Per-run provenance: resolved `config.json`, `environment.json` and `identity.json` next to the checkpoints.
- Central experiment table: the CLI writes `results/experiments.parquet` under the run root. The M1 Kaggle notebook writes `metrics/experiments.parquet` under its campaign root. Explicit Arrow schema, process lock and atomic replacement protect updates. There is no CSV/JSON fallback disguised as Parquet.
- Each row records actual config/seed/code/environment fingerprints, validation/test metrics, elapsed session training time and status. Git hashes are not invented. Failed and paused runs remain visible.
- A separate test ledger prevents automatic test reruns. If a process crashes in the interval between starting and committing test evaluation, continuation halts for explicit reconciliation.

Use a local/persistent filesystem with working advisory locks and atomic rename. Object-store URLs are not supported as direct output roots. Back up or sync files after safe checkpoint boundaries.

## Aggregation

```bash
python scripts/aggregate.py --input results/experiments.parquet --output results/summary.parquet
```

The aggregator uses complete non-synthetic rows with exactly the selected 5 or 3 seeds. It groups by scientific config, protocol, data/preprocessing identity, code, environment and device. Missing/duplicate seeds or incompatible cohorts are errors; it never chooses the best repeat. Output contains validation and test **mean, sample variance and sample standard deviation (`ddof=1`)**, cohort size and the validation seed-std gate. Empty/no-real-result input writes no summary. Each real loader provides the split and preprocessing hashes used for cohort identity.

## Tests and verification

```bash
python -m unittest discover -s tests -v
python scripts/verify_phase1.py --device cpu
python scripts/verify_phase1.py --device cuda
python -m compileall -q src scripts tests train.py
```

The unit suite uses temporary directories and synthetic data; it does not leave benchmark results. It checks all five configs and source checksums, seed independence, RNG capture/restore, FP32 and nested autocast exclusion, optimizer decay scope/LR milestones, M5 class weights, atomic writes, sampler resume, exact interrupted/uninterrupted model/optimizer/scheduler equality with stochastic inputs/dropout, a real subprocess SIGTERM, test-once behavior, logging and ddof=1 aggregation. Three real Parquet integration tests require PyArrow, including a Parquet-backed session pause/resume. A missing dependency is explicitly reported as a skip by unittest; the stricter `verify_phase1.py` rejects missing pins or any skipped tests.

The Phase 1B CPU acceptance criteria require the strict preflight and a full suite without skips. The Phase 1 report records those command outcomes. The Kaggle M1 deployment and its GPU diagnostics have separate evidence in the [published result bundle](results/M1-CIFAR10/README.md).

## Repository maintenance

Raw data, caches, secrets, checkpoints, and temporary run outputs are excluded by `.gitignore`. Canonical split manifests and the curated M1 result bundle are versioned. Full checkpoints and training logs are distributed with the checksummed release archive. The [integration audit](docs/m1-integration-audit.md) records which historical workflows remain in the tree. The downloadable source export contains `SOURCE_COMMIT` with the build's actual Git commit; initialize/commit your own checkout before running experiments so future checkpoints record your real HEAD.

Do not regenerate the scientific contract to make an unreviewed config edit pass. Document a new scientific protocol version and its consequences first. Full reference training begins only in its corresponding phase.
