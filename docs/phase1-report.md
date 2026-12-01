# Phase 1 implementation and verification report

Date: 1 December 2026. **Phase 1 remains OPEN; infrastructure is implemented and its CPU core has been tested.**

The repository is `tinyfault/`. Every source file listed below was created for this phase, including unchanged copies of the two authoritative documents. The pre-existing `phase0-spec-v1.md` in the parent workspace was not modified. No external repository was pushed, no raw dataset was downloaded, no real architecture was implemented and no full training/quantization/fault-injection run was started.

## What was implemented

- Modular Python packages for datasets, models, generic training, evaluation, tracking and utilities; configurations, scripts, tests and empty data/checkpoint/result directories.
- Five detailed YAMLs and shared defaults, with immutable scientific/source checksums. No intended change to agreed architectures, preprocessing or optimizer/scheduler recipes.
- Strict FP32 execution policy, disabled autocast/AMP/TF32, finite loss/gradient checks, seeded RNG management and split-seed independence.
- Five-seed default and explicitly separate three-seed protocol; no pooling between protocols.
- Actual Parquet writer/reader with explicit Arrow schema, process lock and atomic updates, plus a central JSONL event logger. Parquet is a required dependency, not an emulated format.
- Generic SGD/Adam and cosine/multistep/constant scheduling; resumable acknowledged batch sampler with singleton merge; atomic last/best checkpoints; 600-second safe-boundary timer; SIGINT/SIGTERM handling.
- Full model/optimizer/scheduler/config/code/epoch/sampler/Python/NumPy/Torch CPU/CUDA RNG checkpoint contents and strict resume identity checks.
- At-most-once test ledger and pure aggregation of complete real cohorts with mean, sample variance and sample standard deviation (ddof=1).
- Prepared CLI, source-only wheel build, pinned environment recipes, .gitignore and comprehensive README.

## Actual tests and commands

The existing read-only CPU research interpreter was used for executable tests because installation into a fresh environment failed at package-index DNS. The exact test environment is recorded in `validation.json`. It has Python 3.12.12, Torch 2.10.0, NumPy 2.3.4, PyYAML 6.0.3 and FileLock 3.21.2. PyArrow is absent; CUDA is unavailable. No claim is made that the clean pinned environment or any cloud GPU has been verified.

```bash
/Users/pouyanshams/miniconda3/envs/mlenv/bin/python -m unittest discover -s tests -v
```

Actual result: **51 tests, 48 passed, 3 skipped, 0 failures**, in 6.180 seconds. Full output is in `test-output.txt`.


The passing tests include exact interrupted/uninterrupted equality of final model, optimizer and scheduler state with dropout and stochastic Python/NumPy/Torch input perturbations; safe mid-epoch sampler continuation; an actual subprocess SIGTERM and saved paused checkpoint; RNG round trips; nested autocast exclusion and FP32 gradients; independent split ordering; all five locked recipes/shapes/count metadata; optimizer decay scope/LR milestones; M5 training-class weights; atomic failure preservation; JSON logging; test-once and crash-ambiguity behavior; and ddof=1 cohort aggregation.

The three skipped tests are actual Parquet round-trip/idempotence, five-seed Parquet-to-aggregation, and Parquet-backed session pause/resume. Engine isolation tests use an explicitly named MemoryTracker test double. They do not prove Parquet integration.

| Verification | Actual result |
|---|---|
| `python -m unittest discover -s tests -v` | 48 passed, 3 skipped, 0 failures; exit 0 with explicit skips |
| `python scripts/verify_phase1.py --device cpu` | Exit 2: missing `pyarrow==22.0.0`; Phase 1 acceptance correctly refused |
| `python scripts/preflight.py --device cpu` | Exit 2 for the same missing dependency |
| `python train.py --config configs/m1_resnet8.yaml --seed 0 --device cpu --smoke-test ...` | Exit 2: actual Parquet dependency required; no synthetic benchmark result written |
| Production CLI with the same model/seed and CPU | Exit 2 at the deferred Phase 2 loader; no result/checkpoint artifacts created |
| CLI dry runs (five/default and three-seed) | Passed in the unit suite |
| `python3.12 -m compileall -q src scripts tests train.py` | Exit 0 |
| `ruff check --select F,E9 --no-cache src scripts tests train.py` | Exit 0; all checks passed (Ruff 0.15.17) |
| `python -m pip wheel . --no-deps --no-build-isolation --no-index --wheel-dir /tmp/tinyfault-phase1-wheels` | Exit 0; local wheel built, no dependency installation implied |
| `git check-ignore -v --no-index data/raw/example.bin checkpoints/run/model.pt results/experiments.parquet .env secrets/example.pem` | Exit 0; all requested categories ignored |
| Isolated install with `uv pip install --python .venv/bin/python -r requirements/local.txt` | Exit 2: PyPI DNS resolution failed; no clean-environment compatibility claim |

## Exact environment setup

Run in the repository root. Choose the local or cloud branch after creating the pinned interpreter environment:

```bash
conda env create -f environment.yml
conda activate tinyfault
python -m pip install pip==25.3 setuptools==80.9.0 wheel==0.45.1
```

Local macOS CPU:

```bash
python -m pip install -r requirements/local.txt
python -m pip install --no-deps --no-build-isolation -e .
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/preflight.py --device cpu
python -m unittest discover -s tests -v
```

Cloud NVIDIA Linux x86_64 (CUDA 12.6 official wheel; requires a compatible host driver and persistent output volume):

```bash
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

Run the README's explicitly synthetic Parquet-backed interruption/resume example on that same GPU and persistent volume before closing Phase 1. Do not start the full reference runs during this verification.

## Remaining blockers and deferred work

1. Install PyArrow 22.0.0 and complete all three real Parquet integration tests. Network DNS prevented installation here.
2. Reproduce the pinned environment from scratch on a network-enabled host; instructions and version pins exist, but that installation was not verified here.
3. Run strict verification and the Parquet-backed synthetic pause/resume exercise on the intended cloud GPU. This Mac CPU environment cannot verify CUDA execution or cloud-volume persistence.
4. Real dataset factories and reference models remain intentionally deferred to Phases 2 and 3. The normal training command cannot train a benchmark model until those implementations are connected.
5. Phase 2 must settle and document the remaining synthetic-silence digest-to-offset convention and generate real manifests/class counts. Full details are in `specification-issues.md`.

## Phase 1 acceptance checklist

| Requirement | Implementation / verification |
|---|---|
| Modular repository and clean separation | Implemented |
| PyTorch strictly FP32; AMP/autocast/TF32 disabled | Implemented; CPU tested |
| YAML configs for all five models | Implemented; contract/source checks pass |
| Compatible pins and local/cloud setup | Provided; clean install blocked, cloud unverified |
| Central seed management; split/training independence | Implemented; tested |
| Default five seeds and optional three seeds | Implemented; tested; protocol identities kept separate |
| Central logging and Parquet tracking | Logger tested; real Parquet integration BLOCKED |
| Complete checkpoint/resume and ten-minute cadence | CPU exact-resume, SIGTERM and injected-timer tests pass; GPU verification pending |
| Requested CLI | Prepared and dry-run tested; real loaders/models deferred explicitly |
| Mean, sample variance and sample std, ddof=1 | Pure aggregation tested; Parquet integration pending |
| Synthetic infrastructure unit tests | 48 passing, 3 dependency skips; no full reference training |
| Ignore raw data/checkpoints/caches/secrets | Implemented; ignore behavior checked |
| Comprehensive README | Created |
| Final Phase 1 acceptance | NOT COMPLETE: Parquet, clean install and cloud verification remain open |

## Complete source repository tree and created-file list

All files in this tree are new in `tinyfault/`; existing parent-workspace files are unchanged. Git metadata, virtual environments, caches and build intermediates are excluded from this source inventory. Empty `.gitkeep` markers are included. The export additionally includes `SOURCE_COMMIT` recording the actual build commit.

```text
tinyfault/
  .gitignore
  .python-version
  README.md
  checkpoints/
    .gitkeep
  configs/
    _base.yaml
    m1_resnet8.yaml
    m2_dscnn.yaml
    m3_autoencoder.yaml
    m4_har_cnn.yaml
    m5_mitbih_cnn.yaml
  data/
    .gitkeep
  docs/
    phase0-spec-v1.md
    phase1-report.md
    specification-issues.md
    test-output.txt
    validation.json
    week1-plan.md
  environment.yml
  pyproject.toml
  requirements/
    cloud-cu126.txt
    constraints.txt
    core.txt
    data-phase2.txt
    dev.txt
    local.txt
  results/
    .gitkeep
  scripts/
    _bootstrap.py
    aggregate.py
    capture_environment.py
    preflight.py
    verify_phase1.py
  src/
    tinyfault/
      __init__.py
      cli.py
      config.py
      datasets/
        __init__.py
      evaluation/
        __init__.py
        aggregate.py
        once.py
      models/
        __init__.py
      spec_contract.json
      tracking/
        __init__.py
        events.py
        parquet.py
      training/
        __init__.py
        checkpoint.py
        engine.py
        optim.py
        sampler.py
        smoke.py
      utils/
        __init__.py
        io.py
        precision.py
        provenance.py
        seeds.py
  tests/
    common.py
    fixtures/
      interrupt_worker.py
    test_checkpoint.py
    test_config.py
    test_reproducibility.py
    test_tracking.py
  train.py
```
