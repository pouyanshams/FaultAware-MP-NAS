# Colab Phase 4 preflight — commands only; execution NOT RUN locally

The repository pins torch 2.10.0, torchvision 0.25.0 and torchaudio 2.10.0 from the CUDA 12.6 index, Python 3.12.12 and PyArrow 22.0.0. The reported Colab 2.14.1+cu130 installation is not the project environment. Use a separate interpreter; do not import notebook torch and assume it is the isolated torch.

## 1. Prepare the current uncommitted source on the Mac

The first local packaging attempt failed with `OSError: [Errno 28] No space left on device`. Its incomplete CIFAR transfer archive was removed; all raw datasets and experiment artifacts were preserved. `results/phase4/colab-package` is an incomplete attempt and must not be used as a deployment bundle. Free sufficient space (preferably at least 1 GB) or choose a separate writable storage volume, then use a **new output folder** below. Packaging checks free space before writing, but concurrent downloads can still exhaust it. No successful complete transfer package is claimed.

```bash
cd /Users/pouyanshams/Desktop/tinyfault
/Users/pouyanshams/miniconda3/envs/mlenv/bin/python scripts/package_colab.py \
  --raw-root /Users/pouyanshams/Desktop/tinyfault-datasets \
  --output results/phase4/colab-package-ready
```

This refuses an existing output folder. It packages tracked AND untracked nonignored source, including manifests, and captures actual HEAD/dirty status and file hashes. It does not create a clean checkout or commit. It packages only CIFAR-10 for the requested real M1 batch; ToyCar, HAR, MIT-BIH and Speech are not uploaded. The archive is a deployment snapshot, not another Git repository.

Upload `tinyfault-source.tar.gz`, `cifar-preflight.tar.gz` and `archive-checksums.json` from that folder to a chosen Google Drive folder. Mount Drive in Colab, choose a GPU runtime, and copy these three files into `/content` with the Files panel or `cp`. Keep originals and new results on Drive for persistence. No credentials should be pasted into source files.

## 2. Verify and extract in a fresh Colab session

```python
from google.colab import drive
drive.mount('/content/drive')
```

After copying the three files to `/content`, execute:

```python
import hashlib, json, pathlib, tarfile
base = pathlib.Path('/content')
checks = json.loads((base/'archive-checksums.json').read_text())
for name, expected in checks.items():
    assert hashlib.sha256((base/name).read_bytes()).hexdigest() == expected, name
assert not (base/'tinyfault').exists(), 'Use a fresh destination; preserve old evidence'
(base/'tinyfault-data').mkdir(exist_ok=False)
with tarfile.open(base/'tinyfault-source.tar.gz') as t:
    t.extractall(base, filter='data')
with tarfile.open(base/'cifar-preflight.tar.gz') as t:
    t.extractall(base/'tinyfault-data', filter='data')
m = json.loads((base/'tinyfault/source-manifest.json').read_text())
for name, expected in m['files'].items():
    assert hashlib.sha256((base/'tinyfault'/name).read_bytes()).hexdigest() == expected, name
print('Source inventory matches:', m['git_sha'], 'dirty=', m['git_dirty'])
```

## 3. Isolated exact Python and CUDA dependencies

Use a Colab `%%bash` cell. `uv` is only a bootstrap tool outside the project environment; its installed version is recorded. Project packages come from the existing frozen requirement files. If Python 3.12.12 cannot be installed or any pin cannot resolve, stop and retain the actual error; do not substitute Colab's preinstalled Torch or another Python patch release.

```bash
%%bash
set -euo pipefail
cd /content/tinyfault
python --version
nvidia-smi
python -m pip install uv
uv --version
uv python install 3.12.12
uv venv --python 3.12.12 --seed /content/tinyfault-env
PY=/content/tinyfault-env/bin/python
"$PY" -m pip install pip==25.3 setuptools==80.9.0 wheel==0.45.1
"$PY" -m pip install -r requirements/cloud-cu126.txt
"$PY" -m pip install -r requirements/core.txt
"$PY" -m pip install --no-deps --no-build-isolation -e .
"$PY" -m pip check
"$PY" -c 'import tinyfault,torch,platform; print(platform.python_version(),torch.__version__,torch.version.cuda,torch.cuda.is_available())'
```

Do not install the optional data dependencies unless running the complete dataset-related unit suite. The CUDA preflight only needs core dependencies and CIFAR. A new isolated subprocess has no stale notebook imports and needs no notebook-kernel restart to use its own packages.

## 4. Run and persist bounded CUDA preflight

Choose a new Drive output folder. In a `%%bash` cell:

```bash
%%bash
set -euo pipefail
cd /content/tinyfault
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TINYFAULT_GIT_SHA="$(/content/tinyfault-env/bin/python -c "import json;print(json.load(open('source-manifest.json'))['git_sha'])")"
export TINYFAULT_GIT_DIRTY="$(/content/tinyfault-env/bin/python -c "import json;print(str(json.load(open('source-manifest.json'))['git_dirty']).lower())")"
OUT="/content/drive/MyDrive/tinyfault-phase4-$(date -u +%Y%m%dT%H%M%SZ)"
test ! -e "$OUT"
# Keep the log alongside (not inside) the output directory so the script can create it exclusively.
/content/tinyfault-env/bin/python scripts/colab_preflight.py \
  --raw-root /content/tinyfault-data --output "$OUT" 2>&1 | tee "$OUT.log"
/content/tinyfault-env/bin/python scripts/capture_environment.py --output "$OUT/environment.json"
/content/tinyfault-env/bin/python -m pip freeze --all > "$OUT/installed-freeze.txt"
cp source-manifest.json "$OUT/source-manifest.json"
echo "$OUT"
```

The script requires Linux x86_64, exact Python, all applicable core/shared/Torch pins, actual CUDA 12.6 wheels and a GPU identified as T4. It records full `nvidia-smi` (including driver), actual VRAM, capability, environment/source identity, all-five-model finite FP32 forward/backward probes, actual CIFAR M1 input, and checkpoint model/output plus CUDA/CPU RNG round-trip. No optimizer update or training epoch occurs. M2 remains synthetic-only; other non-M1 GPU probes are explicitly synthetic shape checks.

Failure writes `cuda-preflight.json` with FAIL and raises; success requires actual CUDA execution. Return the output directory and log for review. Until then all Colab execution criteria are **NOT RUN**, regardless of this script's local syntax/tests or the availability of a T4.

Optional complete unit suite (no full training): install `requirements/data-phase2.txt` in the same interpreter, run `pip check`, then `python -m unittest discover -s tests -v`. This is separate from the minimal CUDA preflight above.

No Docker, provisioning, full training, architecture changes or dependency-pin changes are part of this procedure. The existing GPU Dockerfile was inspected for its cu126 recipe only; it is not built.
