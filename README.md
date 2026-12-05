# TinyFault — FP32 experiment infrastructure

Phase 1 implements a modular experiment foundation for five small reference networks. The scientific source of truth is the unchanged pair [`docs/week1-plan.md`](docs/week1-plan.md) and [`docs/phase0-spec-v1.md`](docs/phase0-spec-v1.md). See [`docs/specification-issues.md`](docs/specification-issues.md) for explicit restrictions and unresolved details, and [`docs/phase1-report.md`](docs/phase1-report.md) for the actual verification results and complete file inventory.

**Status: Phase 1B ARM64 CPU workflow PASS under the existing acceptance criteria; Phase 1 remains OPEN pending NVIDIA cloud GPU verification.** The recorded Docker run passed all 51 tests without skips, strict CPU verification and separate-container synthetic pause/resume. A direct checkpoint audit confirms model/optimizer/scheduler/sampler, metrics and global training RNG equality, but finds different private DataLoader generator states; whole-checkpoint RNG equality is not claimed. See the [official acceptance audit](docs/phase1-report.md) and [full execution evidence snapshot](docs/phase1b-cpu-acceptance.json). No real dataset was downloaded, no reference architecture was implemented and no full training, quantization or fault injection was performed. Synthetic tests do not supply benchmark results.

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

**Audited CPU outcome, 4 December 2026:** all 21 recorded commands exit 0; CPU image `sha256:b8e7107a013b66f04d64bac84decbdbd991b46e9852220ff8f367afca80fce8f` is Linux/arm64. Both unittest and strict verification pass 51/51 with no skips, including all three real Parquet integration tests. Model/optimizer/scheduler/sampler and global training RNG states match in the existing final checkpoints. Private `loader_rng` differs by one extra DataLoader base-seed draw, outside the existing equality assertions. Live Docker re-inspection by the audit task remains socket-denied; original successful build/inspection logs are retained in the [evidence snapshot](docs/phase1b-cpu-acceptance.json). `pip freeze` exits 0 but warns that editable-source Git discovery is unavailable; pinned versions are still recorded. The [earlier command log](docs/phase1b-command-log.txt) is historical evidence of a separate blocked attempt. The untracked root `phase1-report.md` is retained as a historical duplicate; `docs/phase1-report.md` is authoritative.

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

Optional loader packages are pinned in `requirements/data-phase2.txt`; install them when implementing Phase 2. They are not required to claim that a real loader exists. Optional lint tooling is in `requirements/dev.txt`.

Version pairing and precision guidance are based on the [official PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/), [reproducibility guidance](https://docs.pytorch.org/docs/2.10/notes/randomness.html), and [CUDA semantics](https://docs.pytorch.org/docs/2.10/notes/cuda.html).

## Configuration and scientific contract

Each model YAML extends `configs/_base.yaml`. Every resolved config contains the dataset version, split policy, full preprocessing specification, architecture parameters, expected counts, training recipe, evaluation rule and infrastructure controls.

| Config | Model | Epochs | Batch | Main validation metric |
|---|---|---:|---:|---|
| `configs/m1_resnet8.yaml` | ResNet-8, width 16 | 200 | 128 | accuracy |
| `configs/m2_dscnn.yaml` | DS-CNN | 36 | 100 | accuracy |
| `configs/m3_autoencoder.yaml` | shared FC AutoEncoder | 100 | 512 | mean per-machine ROC-AUC |
| `configs/m4_har_cnn.yaml` | HAR 1D CNN | 100 | 64 | six-class Macro-F1 |
| `configs/m5_mitbih_cnn.yaml` | MIT-BIH 1D CNN | 60 | 256 | N/S/V/F Macro-F1 |

```bash
python train.py --config configs/m1_resnet8.yaml --seed 0 --dry-run
python train.py --config configs/m2_dscnn.yaml --seed-protocol three --dry-run
```

Dry runs validate source-document checksums, inheritance, scientific fingerprints and the strict FP32 policy. They create no experiment or checkpoint. Duplicate YAML keys and cyclic inheritance are errors. Editing an architecture, frontend or recipe without a protocol revision is rejected. Runtime `--device` and `--output-root` do not alter the scientific recipe.

Split seed **20261121** is independent of training seeds. Split ordering is SHA-256 based and never consumes training RNG streams. The default training protocol is **0–4**; `--seed-protocol three` selects **0–2** as an explicitly separate reduced-resource protocol. Omitting `--seed` requests all seeds in the selected protocol sequentially. Selecting seed 3 or 4 in the three-seed protocol is an error.

## Production CLI and integration boundaries

The requested interface is prepared:

```bash
python train.py --config configs/m1_resnet8.yaml --seed 0
```

**At Phase 1 this command intentionally exits 2 with `loader is deferred to Phase 2`.** It does not download data, substitute a synthetic dataset, train a different architecture or write a fake experiment. Dataset and model factories are explicit extension points in `datasets/` and `models/`. Later implementations must construct `training.engine.Components`: a float32 model, train dataset, evaluation callback, actual split/preprocessing fingerprints and, for M5, train-only class counts. Wire those factories into the marked CLI boundary when their phases are completed; a synthetic path must never become the default.

The generic engine already implements FP32 forward/backward, finite gradient checks, configured SGD/Adam, configured cosine/multistep/constant scheduling, validation checkpoint selection, and test-once tracking. Real task-specific validation and clip-level anomaly evaluation remain future callback implementations. Callbacks run inside `no_grad`, eval mode and an explicitly disabled autocast context; they must follow their locked dataset evaluation semantics.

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

On the cloud verification host, use `--device cuda` and a persistent mounted path in both commands. This is a small synthetic infrastructure exercise, not authorization to start the 25 reference runs. Artificial `--stop-after-steps` is rejected outside synthetic mode.

## Checkpoint and resume semantics

Each run owns `checkpoints/<run_id>/last.pt` and `best.pt`. Saves are temporary-file-plus-atomic-replace on the same filesystem; the prior checkpoint survives a failed write. A session lock prevents concurrent writers to the same run.

A checkpoint contains model state, optimizer, scheduler, full resolved config, actual Git HEAD (nullable only if no commit exists), source digest, environment identity, seed/protocol, completed-epoch count, global step, best metric/epoch, Python RNG, NumPy RNG, Torch CPU/CUDA RNG states, DataLoader generator state and sampler position. **Epoch is the number of completed epochs; sampler cursor counts completed optimizer updates in the current epoch.** Gradient tensors are not needed because the next batch starts with zero_grad.

The 600-second monotonic timer is checked at completed optimizer boundaries; best/epoch/end/pause checkpoints are additional. SIGINT/SIGTERM request a safe stop after the current update. A hard kill restores the previous periodic checkpoint. Exact resume requires the same code, device, environment and data identity and currently requires `num_workers=0`. The last singleton batch is merged into its predecessor; samples are not silently dropped.

Resume only from that run's `last.pt`; `best.pt` is a validation-selected model, not an accepted resume shortcut. Mismatched configuration, seed/protocol, sampler shape, source or environment is an error. Existing completed runs reconcile their tracking row without evaluating test again.

Checkpoints contain Python/NumPy RNG state and use `torch.load(..., weights_only=False)`. **Load only trusted local checkpoints.** This is not a loader for arbitrary pretrained files from the internet.

## Logging and experiment tracking

- JSONL events: `logs/<run_id>/events.jsonl` with timestamps, step loss, epoch validation, checkpoint, pause and failure events.
- Per-run provenance: resolved `config.json`, `environment.json` and `identity.json` next to the checkpoints.
- Central experiment table: `results/experiments.parquet`. Explicit Arrow schema, process lock and atomic replacement protect updates. There is no CSV/JSON fallback disguised as Parquet.
- Each row records actual config/seed/code/environment fingerprints, validation/test metrics, elapsed session training time and status. Git hashes are not invented. Failed and paused runs remain visible.
- A separate test ledger prevents automatic test reruns. If a process crashes in the interval between starting and committing test evaluation, continuation halts for explicit reconciliation.

Use a local/persistent filesystem with working advisory locks and atomic rename. Object-store URLs are not supported as direct output roots. Back up or sync files after safe checkpoint boundaries.

## Aggregation

```bash
python scripts/aggregate.py --input results/experiments.parquet --output results/summary.parquet
```

The aggregator uses complete non-synthetic rows with exactly the selected 5 or 3 seeds. It groups by scientific config, protocol, data/preprocessing identity, code, environment and device. Missing/duplicate seeds or incompatible cohorts are errors; it never chooses the best repeat. Output contains validation and test **mean, sample variance and sample standard deviation (`ddof=1`)**, cohort size and the validation seed-std gate. Empty/no-real-result input writes no summary. Sample counts and split hashes come from real future loaders, not invented metadata.

## Tests and verification

```bash
python -m unittest discover -s tests -v
python scripts/verify_phase1.py --device cpu
python scripts/verify_phase1.py --device cuda
python -m compileall -q src scripts tests train.py
```

The unit suite uses temporary directories and synthetic data; it does not leave benchmark results. It checks all five configs and source checksums, seed independence, RNG capture/restore, FP32 and nested autocast exclusion, optimizer decay scope/LR milestones, M5 class weights, atomic writes, sampler resume, exact interrupted/uninterrupted model/optimizer/scheduler equality with stochastic inputs/dropout, a real subprocess SIGTERM, test-once behavior, logging and ddof=1 aggregation. Three real Parquet integration tests require PyArrow, including a Parquet-backed session pause/resume. A missing dependency is explicitly reported as a skip by unittest; the stricter `verify_phase1.py` rejects missing pins or any skipped tests.

An ordinary unittest exit 0 with skipped tests is **not Phase 1 acceptance**. Cloud GPU preflight and Parquet-backed smoke/resume must pass before changing the status. The complete actual command outcomes are in the report; no GPU measurements or experimental accuracy tables have been fabricated.

## Repository maintenance

Raw data, caches, secrets, large checkpoints, logs and results are excluded by `.gitignore`; only empty directory markers are tracked. Keep real split manifests and preprocessing metadata versioned when Phase 2 creates them. The downloadable source export contains `SOURCE_COMMIT` with the build's actual Git commit; initialize/commit your own checkout before running experiments so future checkpoints record your real HEAD.

Do not regenerate the scientific contract to make an unreviewed config edit pass. Document a new scientific protocol version and its consequences first. Full reference training begins only in its corresponding phase.
