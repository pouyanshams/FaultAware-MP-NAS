# TinyFault — Kaggle migration and bounded verification

Kaggle is now the primary execution platform. Preserve previous Colab artifacts as history; do not execute the old Colab workflow for new acceptance. The migration notebook is `kaggle/tinyfault_kaggle_preflight.ipynb`. It is deliberately unexecuted locally.

## Environment and scope

The user inspected 2 × Tesla T4 (14.56 GB each), Python 3.13.16, Torch 2.11.0+cu130 and CUDA 13.0 on Kaggle. These are host observations reported by the user, not project acceptance results. The actual driver version must be captured at execution. The frozen repository still requires Python **3.12.12**, Torch **2.10.0** from **cu126**, torchvision **0.25.0**, torchaudio **2.10.0**, PyArrow **22.0.0**, and the existing core, constraints and Phase 2 reader pins. The notebook runs project commands through a separate exact interpreter. It never uses the notebook kernel's Torch as the project environment.

Select **GPU T4 ×2** and enable **Internet** for package installation. Use one selected physical GPU (0 or 1) per process via `CUDA_VISIBLE_DEVICES`; it becomes logical `cuda:0`. Inventory both physical GPUs. Do not introduce DDP, DataParallel, batch scaling, new seeds or new optimizer behavior. This package runs only probes and a four-update diagnostic; full reference training remains unauthorized. M2 is synthetic-only while its dataset pipeline is pending.

## Transfer the current source

The final ready-to-upload files are under `results/kaggle-migration/source-transfer/`:

- `tinyfault-kaggle-source.tar.gz`
- `archive-checksums.json`
- `source-manifest.json` (also inside the archive)

Upload the archive and checksum JSON together as a **private Kaggle dataset/input**, then attach it to the notebook. Import the notebook from the repository's `kaggle/` folder. No repository clone or Git checkout is needed. The manifest captures actual HEAD, branch, dirty status and every included file's size/SHA-256, including uncommitted implementation. Hashes establish transfer integrity against the Mac snapshot, not an external digital signature.

To regenerate after any source edit, use a **new output directory**:

```bash
cd /Users/pouyanshams/Desktop/tinyfault
PY=/Users/pouyanshams/miniconda3/envs/mlenv/bin/python
"$PY" scripts/kaggle_transfer.py --plan --output results/kaggle-migration/source-transfer-NEW
"$PY" scripts/kaggle_transfer.py --output results/kaggle-migration/source-transfer-NEW
```

The plan checks free space, conservative archive/manifest overhead and a 16 MiB reserve before creating output. Packaging streams directly to a new archive without a temporary full copy; existing outputs are refused. Raw datasets, checkpoints, results, logs, environments, Git objects and caches are excluded. Selected source documentation and old Colab source files remain included for compatibility/tests, but the Kaggle notebook invokes no Colab/Drive execution. Large split lists are replaced in this transfer by a small SHA-256 reference to all 16 existing manifests; those original files remain untouched in the repository.

The notebook rejects unsafe/duplicate archive members, verifies the archive checksum and every file before project imports, then rejects extra included source. Actual host provenance is passed with `TINYFAULT_GIT_SHA` and `TINYFAULT_GIT_DIRTY`.

## Dataset integration without downloads or raw copies

Attach the original existing datasets separately using Kaggle inputs. Set `DATA_ROOTS` in cell A to the parent directory expected by each unchanged factory:

| Entry | Directory that must exist below its configured root |
|---|---|
| M1 | `cifar-10-batches-py/` with the five train batches, test batch and batches.meta |
| M3 | `ToyCar/train/`, `ToyCar/test/`; original `dev_data_ToyCar.zip` beside ToyCar for exact prior CRC metadata |
| M4 | `human+activity+recognition+using+smartphones/UCI HAR Dataset/`; original `UCI HAR Dataset.zip` beside that inner dataset directory |
| M5 | `mit-bih-arrhythmia-database-1.0.0/`, including .hea/.dat/.atr records and SHA256SUMS.txt |

Example, if the input mount has the matching structure:

```python
DATA_ROOTS = {
    'M1': Path('/kaggle/input/YOUR-CIFAR-INPUT'),
    'M3': None,
    'M4': None,
    'M5': None,
}
```

Each root is independent; do not merge/copy raw data into the repository or rely on another Kaggle dataset's reshuffled CSV/preprocessed variant. Attach already extracted original files in the required hierarchy. The notebook does not extract/download large raw archives. Leave missing inputs as `None`: that model's real-data criterion is NOT RUN, never a synthetic replacement. No Speech Commands substitution is allowed.

For every attached dataset, the existing loader reruns integrity, preprocessing and leakage checks and writes manifests to the new output folder. All four generated JSON files per dataset must match the captured Mac **byte count and SHA-256 exactly**; different raw inventory, statistics, splits or metadata fail. A small actual training batch then passes through its actual model and loss in FP32, with zero optimizer updates. M5 uses its actual training-only weights; synthetic M5 uses equal synthetic counts solely for shape testing.

Original archive CRC flags are part of the existing preprocessing fingerprint. Omitting ToyCar/HAR's original archive when it was present on the Mac changes that metadata and therefore fails exact comparison, even if extracted samples appear identical. Preserve that evidence or investigate the mismatch; do not edit the manifest, change a split or silently waive it. Floating-point/statistics differences across architectures likewise remain visible failures for investigation.

## Frozen installation sequence

The notebook logs every installation command and exit code. The only kernel-environment bootstrap package is uv, whose actual version is recorded. Project packages live in `/tmp/tinyfault-kaggle-env`, outside saved outputs, and execute in subprocesses. Inherited PYTHONPATH/PYTHONHOME are removed to prevent system-package leakage. The kernel's Python/Torch are not replaced.

```bash
# Run by notebook subprocess cells, with their logged environment:
python -m pip install --no-cache-dir uv
uv --version
uv python install 3.12.12
uv venv --python 3.12.12 --seed /tmp/tinyfault-kaggle-env
PY=/tmp/tinyfault-kaggle-env/bin/python
# cd to the verified extracted source first
"$PY" -m pip install --no-cache-dir pip==25.3 setuptools==80.9.0 wheel==0.45.1
"$PY" -m pip install --no-cache-dir -r requirements/cloud-cu126.txt
"$PY" -m pip install --no-cache-dir -r requirements/core.txt
"$PY" -m pip install --no-cache-dir -r requirements/data-phase2.txt
"$PY" -m pip install --no-deps --no-build-isolation -e .
"$PY" -m pip check
"$PY" -m pip freeze --all
```

The notebook creates the environment only if absent, verifies an existing interpreter is exactly 3.12.12, then installs/checks the same pins. If the exact Python, wheels, Internet or compatible driver is unavailable, the installation check fails with logs retained; no fallback to 3.13/Torch 2.11/cu130 is accepted. Additional data-reader transitive packages follow the existing requirements; no new lock/pins are invented. The project's current requirements are not a complete hash-locked transitive environment, so full freeze/environment evidence must be retained for later acceptance.

Every project subprocess receives `PYTHONHASHSEED=0`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, the chosen GPU mask and actual captured Git metadata. CUDA build 12.6 is distinguished from the driver's advertised compatibility version. The script verifies both physical T4s, one visible selected device, capability 7.5, actual CUDA availability, precise dependency versions, strict FP32/no autocast/TF32 and deterministic settings.

## Checkpoints and bounded resume

All five actual architectures receive synthetic CUDA forward/backward probes. Attached datasets receive independent real-data probes. The complete test suite runs with zero failures/errors/skips required.

The checkpoint round-trip reuses the existing version-1 serializer/CPU-mapped loader and checks a new CUDA model, initial optimizer/scheduler, sampler/generator, provenance, position and Python/NumPy/Torch CPU/CUDA RNG states and next draws. It has zero optimizer steps and does not by itself establish training resume.

With verified CIFAR, `kaggle_diagnostic.py` uses exactly 512 training images, frozen batch 128, seed 0, the actual M1 model/optimizer/loss and one **diagnostic** epoch (four updates). Both diagnostic evaluation subsets also contain only training images. The baseline finishes uninterrupted; a separate process pauses after step 2; another restores last.pt and finishes step 4. Model/optimizer/scheduler/sampler/global RNG/position/loss/metric/provenance comparisons and actual Parquet integrity/exclusion must pass. Diagnostic records are excluded from scientific aggregation. No benchmark quality claim is made from training-only diagnostic metrics.

The complete paused tree is preserved as `diagnostic/portable-paused/` before resume. The known extra private DataLoader iterator seed draw is checked and reported separately as exact equality FAIL/known-one-draw true. No loader implementation is changed. Any other difference fails the core comparison.

## Save outputs, export and restore across sessions

New outputs go under `/kaggle/working/tinyfault/run-<UTC>-<UUID>/`. Source, environments and raw inputs are separated; environments/source execution use `/tmp` and must be reconstructed in another session. Working files alone are not proof of persistent saved-version storage.

Cell E exports all artifacts (including preparation failures, logs and checkpoints) as `exports/kaggle-evidence.tar.gz`, with `exports/files.json` and `export-verification.json`. The index hashes every included artifact; the archive is streamed and its file contents are read back and checked. Nothing from raw inputs or the installed environment is exported. An export failure retains original files and marks FAIL.

Download the archive, or save the notebook output version. Kaggle's documented **Save & Run All** executes a separate fresh session, so it repeats this bounded notebook and creates a new run ID rather than preserving the current interpreter. After that version finishes, verify its output files are available; the local preparation cannot claim this has happened. Use the actual saved output version as an attached input for restoration.

In a new Kaggle session, use the same source bundle, exact environment, selected physical GPU and dataset roots. Set:

```python
PREVIOUS_RUN = Path('/kaggle/input/YOUR-SAVED-OUTPUT/tinyfault/run-ORIGINAL')
```

That folder must contain `exports/files.json` and `diagnostic/portable-paused/`. The script verifies hashes before any checkpoint load, copies only the verified artifact tree into a new owned output directory and resumes the portable paused tree in a separate process. The original read-only output is preserved. It compares with that saved baseline and reports `cross-session-resume.json`. Load only your own trusted checkpoints: the existing format contains Python pickle state, and hashes alone do not authenticate a third party.

The existing resume identity requires exact config/source/environment/dataset/device/seed/topology equality. The environment executable uses a stable path to avoid an incidental mismatch, but changes to Kaggle's base OS/driver/hardware/runtime may still invalidate identity. The script must fail rather than bypass that check. Cross-session persistence remains NOT RUN until this actual saved-output restoration succeeds; local export/restore tests prove only the mechanism.

## Evidence and stop condition

The output contains `kaggle-preflight.json`, `.log`, `source-integrity.json`, `dependency-inventory.txt`, `hardware-inventory.txt`, `checkpoint-roundtrip.json`, `resume-comparison.json`, per-dataset manifests/results, test output/summary, installation/process command logs and export verification. Each acceptance stage is independent PASS/FAIL/NOT RUN. Missing data or a pending saved-output restore leaves overall acceptance INCOMPLETE. The notebook preserves evidence when later checks fail and skips dependent stages after preparation failure.

This completes migration preparation, not remote acceptance. No full reference training, Phase 5, Docker, paid provisioning, quantization or fault injection is part of this package. Phase 2 remains OPEN until Speech Commands V2 is implemented and validated.

Official platform references inspected for this procedure:
- https://www.kaggle.com/docs/notebooks — output storage and fresh Save & Run All execution.
- https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md — GPU/Internet/input metadata and T4 ×2 machine selection.
