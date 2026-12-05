# Phase 4B — Google Colab Tesla T4 CUDA preflight

This is a bounded integration check, not scientific training. CUDA acceptance is **NOT RUN** until actual notebook evidence is returned. The T4, approximately 15 GB VRAM, driver 580.82.07 and driver CUDA compatibility 13.0 are user-reported; they are not measurements from this preparation. Driver compatibility 13.0 does not require using cu130 project wheels. The frozen files require Python **3.12.12**, Torch **2.10.0** / CUDA **12.6**, torchvision **0.25.0**, torchaudio **2.10.0**, PyArrow **22.0.0**, and all existing core/shared pins.

Use [tinyfault_cuda_preflight.ipynb](../colab/tinyfault_cuda_preflight.ipynb). Run its cells in order in a Colab GPU runtime. Local macOS, CPU and Apple MPS cannot satisfy its CUDA checks. No Docker or cloud provisioning is involved.

## 1. Prepare and transfer the current source

On the Mac, from the existing repository:

```bash
cd /Users/pouyanshams/Desktop/tinyfault
PY=/Users/pouyanshams/miniconda3/envs/mlenv/bin/python
"$PY" scripts/package_colab.py --plan --output results/phase4b/source-transfer
# Only if the plan reports sufficient_space=true and this output does not exist:
"$PY" scripts/package_colab.py --output results/phase4b/source-transfer
```

The final prepared bundle is `results/phase4b/source-transfer/tinyfault-source.tar.gz`, with `archive-checksums.json` and a separate `source-manifest.json`. If that directory already exists, use the existing verified bundle or choose a new output name; never overwrite it. A snapshot stops representing the current tree if any included file is edited: regenerate into a new directory before transferring subsequent changes.

The packager inventories actual current files, including uncommitted implementation, captures actual Git SHA/branch/dirty status, and hashes every file. It estimates the uncompressed source plus conservative tar/manifest overhead and a 16 MiB reserve, checks free space **before creating the output directory**, then streams the archive with no temporary full copy. Concurrent downloads can still consume space after the check: retain any failure, use a fresh destination after resolving it, and do not delete project files to make room.

Included: `src/`, `configs/`, `requirements/`, `scripts/`, `tests/`, `colab/`, `train.py`, `pyproject.toml`, `README.md`, `.python-version`, `environment.yml` and the selected frozen/implementation documentation. Hidden/cache/generated package metadata are excluded. Raw data, `results/`, checkpoints, previous evidence, `.venv/`, logs and `.git/` are excluded. This is a deployment snapshot, not another repository or a clean checkout.

Upload **only** the new `tinyfault-source.tar.gz` and `archive-checksums.json` to Google Drive's `MyDrive/TinyFault/source/`. Preserve any previous uploaded pair in its own dated folder first, or adjust the notebook's input paths to a new upload folder. Upload/open the notebook separately. Do not upload the earlier incomplete `results/phase4/colab-package` archive, and do not use the historical `docs/colab-phase4.md` CIFAR-packaging commands; this procedure supersedes them. No raw CIFAR data is in this source bundle.

### Manual Drive transfer if an archive cannot safely be created

Generate just the small manifest, then upload the listed existing files through Drive's web UI, preserving their relative paths under a new `MyDrive/TinyFault/source/manual-<unique>/tinyfault/` folder. This does not create an archive or copy raw data. The following command refuses an existing output and checks manifest storage before writing:

```bash
"$PY" - <<'PY'
import hashlib, json, shutil, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
root = Path.cwd().resolve()
assert root == Path('/Users/pouyanshams/Desktop/tinyfault')
sys.path.insert(0,str(root/'scripts'))
from source_transfer import source_files
files = source_files(root)
status = subprocess.check_output(['git','status','--porcelain'],text=True)
m = {'created_utc':datetime.now(timezone.utc).isoformat(),
     'git_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
     'git_dirty':bool(status.strip()), 'git_status':status,
     'git_branch':subprocess.check_output(['git','branch','--show-current'],text=True).strip(),
     'files':{p.relative_to(root).as_posix():{'bytes':p.stat().st_size,
              'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files}}
b = (json.dumps(m,indent=2)+'\n').encode()
assert shutil.disk_usage(root).free > len(b)*2+65536, 'Even manifest storage is unavailable; stop'
out = root/'results/phase4b'/('manual-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
out.mkdir(parents=True,exist_ok=False)
(out/'source-manifest.json').write_bytes(b)
print(out/'source-manifest.json')
print('\n'.join(m['files']))
PY
```

Also upload that manifest as `tinyfault/source-manifest.json`. Set `MANUAL_SOURCE` in notebook B to the Drive folder. Do not edit the manifest or source after capture. If even the small manifest cannot be saved, stop and free unrelated storage yourself or use a writable external volume; no source-integrity claim can be made without the captured hashes.

## 2. Drive layout and source validation

Notebook A mounts `/content/drive` and creates the dedicated Drive directories `source/`, `datasets/`, `checkpoints/`, `results/`, `evidence/phase4/` under `/content/drive/MyDrive/TinyFault/`. Each attempt reserves a timestamp/UUID evidence folder. The source archive is preserved in its own unique Drive source folder; execution uses a verified extraction in `/content`. The environment is ephemeral and recreated as needed; source, checkpoint and evidence remain on Drive.

Notebook B verifies archive SHA-256, rejects unsafe/duplicate/non-file members, bounds expanded size, verifies **every** source file's size/hash and rejects extra included source. The manifest excludes itself from its own file hashes. Hashes establish transfer integrity against the Mac snapshot, not an external digital signature. Only after original file hashes pass is the project verifier imported. Actual captured Git identity is passed using `TINYFAULT_GIT_SHA` and `TINYFAULT_GIT_DIRTY`; no Git checkout or fabricated clean status is used.

## 3. Exact isolated installation

Notebook C executes these commands using its unique paths and records each command and exit code on Drive. `uv` is an external bootstrap utility; its actual version is recorded. The venv excludes Colab system site-packages, so preinstalled Torch 2.14.1+cu130 is neither reused nor uninstalled. No project pins are changed.

```bash
python --version
nvidia-smi
python -m pip install uv
uv --version
uv python install 3.12.12
uv venv --python 3.12.12 --seed /content/tinyfault-env-UNIQUE
PY=/content/tinyfault-env-UNIQUE/bin/python
cd /content/tinyfault-UNIQUE/tinyfault
"$PY" -m pip install pip==25.3 setuptools==80.9.0 wheel==0.45.1
"$PY" -m pip install -r requirements/cloud-cu126.txt
"$PY" -m pip install -r requirements/core.txt
"$PY" -m pip install --no-deps --no-build-isolation -e .
"$PY" -m pip check
"$PY" -m pip freeze --all
```

Do not substitute Python or Torch versions if installation fails. Retain the installation log. Core and cloud requirements suffice for these probes; the complete optional dataset suite is outside this minimal notebook. No large dataset is downloaded. All project imports/execution run through the isolated `PY`, avoiding stale notebook-kernel Torch imports.

## 4. Execute the bounded CUDA probe

The notebook runs the equivalent of:

```bash
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# Git variables are set from the verified host manifest by notebook B.
"$PY" scripts/colab_preflight.py \
  --output /content/drive/MyDrive/TinyFault/evidence/phase4/UNIQUE \
  --existing-output \
  --raw-root /content/drive/MyDrive/TinyFault/datasets \
  --checkpoint-dir /content/drive/MyDrive/TinyFault/checkpoints/UNIQUE
```

`--existing-output` is for the unique directory reserved by the notebook. A previous executed report is refused; a notebook's initial `{"status":"NOT RUN"}` placeholder is accepted once. For standalone execution, omit that flag and use a nonexistent output directory.

Checks require Linux x86_64, exact Python/package pins and `pip check`, CUDA availability, actual T4 identification/capability 7.5, CUDA wheel runtime 12.6, strict FP32 parameters/inputs/outputs/gradients, disabled autocast and TF32, deterministic algorithms and cuDNN settings. Hardware output records actual driver, memory and CUDA compatibility; JSON records runtime versions, actual GPU/capability and available VRAM. A newer driver's advertised CUDA version is distinguished from `torch.version.cuda`.

All five actual model architectures use correctly shaped synthetic batches and backward propagation, with **zero optimizer steps**. M5 uses equal synthetic class counts solely to construct its diagnostic loss; scientific training-only class weights are untouched. M2 remains synthetic-only and real M2 training remains blocked.

For real CIFAR integration, optionally copy the already validated `cifar-10-batches-py/` directory separately to Drive `datasets/`. The loader checks all official batch checksums and uses the frozen training split/preprocessing. Only training samples feed the M1 gradient probe. If absent, the real CIFAR check is **NOT RUN**, and overall acceptance stays incomplete; synthetic M1 does not replace it. There are no optimizer updates or dataset downloads.

The existing version-1 checkpoint serializer saves CUDA model tensors plus the initial optimizer state/parameter groups, scheduler, sampler, position, private loader generator, provenance and all RNG streams. A new model/optimizer/scheduler/sampler/generator is restored, using the existing CPU-mapped loader and CUDA placement. Exact model/output/state comparisons and next-draw Python/NumPy/Torch CPU/CUDA RNG checks must pass. Optimizer state has no momentum because no update is performed. This verifies serialization/device/RNG round-trip, **not a CUDA interrupted training-resume experiment**. The deferred loader iterator discrepancy is unchanged and is not exercised by this round-trip.

## 5. Evidence and acceptance

The six required files are initialized in the new Drive evidence folder, and completed progressively:

- `cuda-preflight.json`: independent PASS/FAIL/NOT RUN criteria and provenance.
- `cuda-preflight.log`: per-stage status snapshots.
- `dependency-inventory.txt`: installation pip check/freeze plus runtime Python/inventory.
- `hardware-inventory.txt`: actual `nvidia-smi` output.
- `source-integrity.json`: original per-file source comparison result.
- `checkpoint-roundtrip.json`: exact state comparisons or failure/NOT RUN.

Additional installation/command logs, preparation failures, manifest and a persistence sentinel are retained. The persistence criterion checks a mounted Drive path, fsynced write and separate-process read; it does not claim that a future Colab session has been tested. Source/dependency/hardware fatal failures stop later execution; independent model failures still allow other models to be checked. Previously saved evidence survives later failures. Nonzero exit/INCOMPLETE is expected when a required check fails or real CIFAR is unavailable; never relabel it PASS.

Return the whole unique evidence folder for acceptance review. Until actual execution, every CUDA/environment/persistent-Drive acceptance check remains **NOT RUN**. Local unit tests and verified source packaging do not constitute GPU acceptance. Keep Phase 2 OPEN pending Speech Commands V2. Stop before full reference training, quantization, fault injection or Phase 5.
