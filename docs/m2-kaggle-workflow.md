# M2 — Speech Commands validation and bounded Kaggle T4 timing

Use the accepted local commit to prepare a new source snapshot. Keep the published M1 notebook and its attached source version as they are. Generate the source archive and its checksum receipt without staging any results or data:

```zsh
cd /Users/pouyanshams/Desktop/tinyfault
PY=/Users/pouyanshams/miniconda3/envs/mlenv/bin/python
"$PY" -B scripts/kaggle_transfer.py --output results/m2-kaggle-source
```

Attach the resulting `tinyfault-kaggle-source.tar.gz` and `archive-checksums.json` as a new private input when ready. Also attach version 2 of `pouyanshaams/tinyfault-datasets`, which contains `raw_archives/speech_commands_v0.02/`, and select Kaggle T4. The path examples below match a source input named `tinyfault-m2-source`. Adjust input mount paths to the notebook's actual paths. Run the Bash block in a Kaggle terminal or a `%%bash` cell. Keep a single visible T4 for the diagnostic, including on a two-T4 runtime.

```bash
set -euo pipefail
SOURCE=/kaggle/input/tinyfault-m2-source
RAW=/kaggle/input/tinyfault-datasets/raw_archives/speech_commands_v0.02
WORK=$(mktemp -d /kaggle/working/tinyfault-m2.XXXXXX)
python - "$SOURCE" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
name = 'tinyfault-kaggle-source.tar.gz'
expected = json.loads((root / 'archive-checksums.json').read_text())[name]
with (root / name).open('rb') as archive:
    if hashlib.file_digest(archive, 'sha256').hexdigest() != expected:
        raise SystemExit('Source archive checksum mismatch')
PY
tar -xzf "$SOURCE/tinyfault-kaggle-source.tar.gz" -C "$WORK"
cd "$WORK/tinyfault"
PYTHONPATH=scripts python - <<'PY'
from pathlib import Path
import json
from kaggle_transfer import verify
root = Path.cwd()
manifest = json.loads((root / 'source-manifest.json').read_text())
if manifest['git_dirty']:
    raise SystemExit('Use a clean committed source snapshot')
print(verify(root, manifest))
PY
export TINYFAULT_GIT_SHA=$(python -c 'import json; print(json.load(open("source-manifest.json"))["git_sha"])')
export TINYFAULT_GIT_DIRTY=0 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4

# Use the repository's isolated Python/Torch CUDA environment on Kaggle.
# If needed, install uv in the notebook's bootstrap environment first.
uv python install 3.12.12
uv venv --seed --python 3.12.12 "$WORK/venv"
PY="$WORK/venv/bin/python"
"$PY" -m pip install -r requirements/cloud-cu126.txt
"$PY" -m pip install -r requirements/data-phase2.txt
"$PY" -m pip check
"$PY" -B scripts/preflight.py --device cuda > "$WORK/runtime-preflight.json"
nvidia-smi > "$WORK/nvidia-smi.txt"
"$PY" -m pip freeze --all > "$WORK/pip-freeze.txt"

"$PY" -B scripts/validate_datasets.py --models m2_dscnn --raw-root "$RAW" \
  --manifest-root "$WORK/validation/manifests" --output "$WORK/validation/report.json"
"$PY" -B scripts/benchmark_m2.py --data-root "$RAW" \
  --validation-report "$WORK/validation/report.json" --output "$WORK/diagnostic-t4"
printf 'Retain the evidence under %s\n' "$WORK"
```

The validation gate covers the complete original corpus, official list and word counts, disjoint speakers and noise partitions, reproducible project split fingerprints, raw file checksums and FP32 input shape. The T4 command requires its PASS report and identical observed fingerprints. It stops after **30 optimizer updates** at seed 0, batch 100, with the frozen active augmentation, dropout, scheduler and FP32 controls. The benchmark reports median and mean batch time, projected training time excluding validation, and CUDA peak allocated and reserved memory. It writes a diagnostic checkpoint and Parquet row without using the held-out test metric. Save the validation, hardware, runtime and benchmark evidence before the Kaggle session ends.

For production, retain the exact validated data and pin one runtime and one visible T4 for all five seeds. Save the original Python executable path in the session evidence and recreate that same absolute path when restoring in a new session. The checkpoint identity includes it. Use a new production output root distinct from the diagnostic root. Inspect test-ledger and checkpoint recovery before relying on a later Kaggle session. Once the official data and T4 gate pass, start one confirmed missing seed at a time with the same verified and sourced interpreter/runtime. Example for seed 0 from the verified source checkout:

```bash
PRODUCTION=/kaggle/working/tinyfault-m2-production/seed-0
# Use this only for a new seed with no existing production artifacts at the path.
test ! -e "$PRODUCTION" && "$PY" -B train.py --config configs/m2_dscnn.yaml \
  --device cuda --seed 0 --data-root "$RAW" --output-root "$PRODUCTION"
```

For an interrupted seed, use the same command with the original output root and `--resume "$PRODUCTION/checkpoints/<run-id>/last.pt"` in place of the fresh-directory check. Preserve each completed seed's checkpoint, final test ledger and Parquet result through a saved Kaggle output version or a verified download. Aggregate the five compatible records only after all seeds complete. M2 retains the frozen 36 epochs, batch 100, multistep Adam schedule and validation mean accuracy gate of 0.90.
