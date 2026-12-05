# Phase 2 — Dataset pipeline implementation and validation

Date: 4 December 2026. **Phase 2 OPEN: M1, M3, M4 and M5 implemented and validated; M2 Speech Commands V2 PENDING DOWNLOAD.**

The user explicitly authorized Phase 2 on native macOS; cloud GPU verification and the private DataLoader RNG discrepancy are deferred. Historical Phase 1 evidence is preserved, not reinterpreted. No real model training, dataset download, Docker rebuild, cloud work or Git index/history operation was performed.

## Actual environment and paths

- Repository: `/Users/pouyanshams/Desktop/tinyfault`.
- Raw data (read only): `/Users/pouyanshams/Desktop/tinyfault-datasets` (formerly `phase1-proje`). No raw data was copied, moved, extracted or modified.
- Interpreter: `/Users/pouyanshams/miniconda3/envs/mlenv/bin/python`, Python 3.12.12.
- Verified installed data packages: SciPy 1.16.3, Librosa 0.11.0, SoundFile 0.13.1 and WFDB 4.3.0. NumPy 2.3.4 and Torch 2.10.0 remain pinned. `pip check`: No broken requirements found.
- An initial isolated `.venv-phase2` install attempt hit package-index DNS errors. The user installed the exact existing pins in mlenv; all final validation used that interpreter. No custom WAV/WFDB decoder was implemented.
- Generated split IDs, raw SHA-256 inventories, normalization statistics, record/subject groups and preprocessing fingerprints: `manifests/phase2/<dataset>/{train,validation,test,manifest}.json`. These are generated metadata, not copies of raw samples.
- Validation artifacts/logs: `results/phase2/`; no pre-existing CPU artifacts overwritten. Features are computed lazily/in memory; no multi-GB ToyCar feature cache is required.

## Counts and input tensors

| Dataset | Train | Validation | Test | FP32 input shape per sample |
|---|---:|---:|---:|---|
| cifar10 | 45,000 | 5,000 | 10,000 | [3,32,32] |
| mitbih | 39,330 | 9,709 | 49,692 | [1,256] |
| toycar | 4,000 | 1,231 | 1,228 | [640] train window; [windows,640] evaluation clip |
| uci_har | 5,899 | 1,453 | 2,947 | [9,128] |

ToyCar counts above are clips. Normal-only training exposes **1,360,000 windows** from 4,000 clips; validation/test retain clip boundaries (418,540 / 417,520 windows). All **6,459 clips** were decoded and feature-extracted successfully. Classification targets are int64 scalar indices; AutoEncoder training returns `(FP32 window, identical FP32 target)`. Evaluation ToyCar targets are binary normal=0/anomaly=1.

## Class distributions

| Dataset / class order | Split | Counts |
|---|---|---|
| cifar10: official classes 0–9 | test | [1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000] |
| cifar10: official classes 0–9 | train | [4500, 4500, 4500, 4500, 4500, 4500, 4500, 4500, 4500, 4500] |
| cifar10: official classes 0–9 | validation | [500, 500, 500, 500, 500, 500, 500, 500, 500, 500] |
| mitbih: N, S, V, F, Q | test | [44240, 1837, 3220, 388, 7] |
| mitbih: N, S, V, F, Q | train | [34717, 810, 3388, 409, 6] |
| mitbih: N, S, V, F, Q | validation | [9496, 6, 202, 3, 2] |
| toycar: normal, anomaly | test | [700, 528] |
| toycar: normal, anomaly | train | [4000, 0] |
| toycar: normal, anomaly | validation | [700, 531] |
| uci_har: WALKING, UPSTAIRS, DOWNSTAIRS, SITTING, STANDING, LAYING | test | [496, 471, 420, 491, 532, 537] |
| uci_har: WALKING, UPSTAIRS, DOWNSTAIRS, SITTING, STANDING, LAYING | train | [966, 868, 800, 1029, 1106, 1130] |
| uci_har: WALKING, UPSTAIRS, DOWNSTAIRS, SITTING, STANDING, LAYING | validation | [260, 205, 186, 257, 268, 277] |

## Integrity and preprocessing

### CIFAR-10
- All five official Python train batches, test batch and metadata match the official MD5 values also distributed in the installed torchvision CIFAR10 reader. Pickle decoding is performed only after digest verification.
- Each class ranks official global train indices using SHA256(`20261121|cifar10-val|id`); first 500 validation, remaining 4,500 train. Test remains the official 10,000 images.
- Scale to [0,1]. Float64 population statistics are fitted to train only; FP32 model inputs divide by max(std,1e-8). Train-only zero padding 4 → uniform crop → horizontal flip p=0.5 → normalization; deterministic validation/test.
- Train channel mean: [0.4910013064236111, 0.48183845392497276, 0.446341273999183].
- Train channel std: [0.24705247453054868, 0.24352984198452393, 0.2614912122298743].

### ToyCar / DCASE 2020 Task 2 development
- 4,000 normal train clips (1,000 per ID 01–04), 2,459 official test-folder clips. Extracted WAV inventory and CRC match the supplied original archive; all decoded clips are finite mono 16 kHz, with unchanged length. Raw SHA-256 inventory retained.
- Clip-level split before windowing, stratified by machine and normal/anomaly label using namespace `toycar-val`; ceil(n/2) validation, remainder test. One shared normal-only training pool across all four IDs.
- SoundFile PCM reading; Librosa explicit periodic Hann, n_fft=win_length=1024, hop=512, center=True, reflect pad, power spectrum, 128 Slaney/Slaney-normalized mel bands 0–8000 Hz; `10*log10(mel+2.220446049250313e-16)`; five consecutive frames, oldest-first/frame-major, stride 1. No added normalization or augmentation.
- Small two-clip cache bounds feature memory. Clip evaluation returns all windows and machine IDs; `clip_score` averages squared reconstruction error over windows/features. `machine_auc` implements tie-aware per-ID ROC-AUC and arithmetic mean across four IDs; both labels required per ID.

| ToyCar split | ID 01 normal/anomaly | ID 02 | ID 03 | ID 04 |
|---|---|---|---|---|
| test | [175, 132] | [175, 132] | [175, 132] | [175, 132] |
| train | [1000, 0] | [1000, 0] | [1000, 0] | [1000, 0] |
| validation | [175, 132] | [175, 133] | [175, 133] | [175, 133] |

### UCI HAR
- All 18 original 128-sample inertial channel files plus labels/subject lists are present, finite, and match the supplied original ZIP CRCs. Official row counts: 7,352 train + 2,947 test; 561-feature vectors are never used.
- Official 21/9 subject separation preserved. SHA namespace `har-val-subject` selects validation subjects **[1,11,21,28]**; remaining 17 official development subjects train. Test subjects **[2,4,9,10,12,13,18,20,24]**.
- Channels: body_acc xyz → body_gyro xyz → total_acc xyz. Statistics use only the 5,899 train windows, all time positions, float64 ddof=0; reused for validation/test. Labels 1–6 map to 0–5, no augmentation.

### MIT-BIH
- WFDB standard physical-unit reader, MLII selected by header name, 360 Hz. All available 48 records’ .hea/.dat/.atr files match the supplied SHA256SUMS.txt; selected 43 records are fully decoded and processed. For record 114, MLII correctly uses channel index 1.
- Paced 102/104/107/217 and leakage record 201 are excluded from samples. DS2 remains the original 22 records including 202; patient alias 201/202 is respected. SHA-ranked four-record combinations use only development labels; first feasible validation records: **[101,109,115,215]**.
- Train records: [106, 108, 112, 114, 116, 118, 119, 122, 124, 203, 205, 207, 208, 209, 220, 223, 230].
- Butterworth order-4 0.5–40 Hz SOS, `sosfiltfilt` SciPy defaults on the full physical MLII record before segmentation. Official .atr R peaks; exact half-open window `[r-90:r+166]`; no first-five-minute removal, boundary padding or augmentation.
- Per-beat float64 population z-score with max(std,1e-8), then FP32. Exact frozen AAMI map retained; unmapped marker symbols excluded and counted rather than converted to Q.
- Across the 43 included records: **39 mapped beats dropped at boundaries**, **2,915 unmapped annotations excluded**. Raw mapped and kept class counts and excluded symbols are recorded per record in the manifest.
- Train-only inverse-frequency class weights normalized to mean 1 over present classes: [0.0008438595174797947, 0.03616823563993337, 0.008647069323596821, 0.07162902412798541, 4.882711811391005]. Compared against the existing training loss builder.
- Validation contains only 6 S beats and 3 F beats. This is the first feasible frozen hash-ranked combination, not a split tuned to increase class counts. It may make validation noisy; no protocol was changed.

## Leakage, reproducibility and checks
- Sample IDs are unique within each split and disjoint across all split pairs. HAR subject and MIT-BIH patient groups are disjoint. ToyCar raw clips never cross splits; MFCC/noise/speaker checks remain pending M2.
- Exact content hash comparison found zero duplicate excess within splits and zero identical contents across split pairs for all four datasets (CIFAR raw pixels, HAR channel arrays, ToyCar raw WAV bytes, MIT normalized beat arrays). This does not claim the absence of near-duplicates or correlations inherent in a dataset.
- All **16 split/metadata JSON files are byte-identical across two independent builds**. Split selection uses the frozen seed 20261121 and does not consume training RNG. Split and preprocessing hashes are retained.
- Full raw arrays are checked finite; all ToyCar clip feature arrays are checked finite. Actual dataset items checked at first/middle/last positions of each split for shape/dtype/labels. This is not a claim that every possible stochastic crop was enumerated.
- Local ZIP CRC / supplied checksum checks establish agreement with downloaded metadata; independent authentication of archive origins was not performed.

## Actual commands and test results

```bash
/Users/pouyanshams/miniconda3/envs/mlenv/bin/python scripts/validate_datasets.py \
  --raw-root /Users/pouyanshams/Desktop/tinyfault-datasets --all-audio-features
/Users/pouyanshams/miniconda3/envs/mlenv/bin/python scripts/validate_datasets.py \
  --raw-root /Users/pouyanshams/Desktop/tinyfault-datasets \
  --output results/phase2/final-validation.json
/Users/pouyanshams/miniconda3/envs/mlenv/bin/python -m unittest discover -s tests -v
```

- Full actual-data validation: PASS for all four datasets. Full ToyCar feature extraction: 6,459/6,459 PASS. Repeat validation and manifest equality: PASS.
- Final full suite: **62 passed, 0 failures, 0 skips**, 8.372 seconds. Includes the original 51 tests plus 11 new dataset/safety tests. Prior intermediate runs (60 and 61 tests) also passed.
- Focused tests cover exact CIFAR hash split, train-only population statistics, restored augmentation RNG, overlap rejection, feasible ECG validation classes, exact ECG slicing/z-score, explicit independent NumPy/SciPy STFT vs Librosa + frame-major flattening, wrong-rate/stereo rejection, clip MSE/per-device tied AUC, path/missing-M2 handling, and prevention of accidental synthetic training from a real-data CLI.
- Evidence: `results/phase2/validation.json`, `full-feature-validation.log`, `final-validation.json`, `final-validation.log`, `tests-final.log`, `acceptance.json`. Existing CPU evidence remains byte-identical.

## Factory interface and safe integration

```python
from tinyfault.config import load_config
from tinyfault.datasets import build_dataset_bundle
bundle = build_dataset_bundle(
    load_config("configs/m4_har_cnn.yaml"),
    raw_root="/Users/pouyanshams/Desktop/tinyfault-datasets",
    manifest_root="manifests/phase2",
)
x, label = bundle.train[0]  # torch.float32 [9,128], torch.int64 label
```

The factory accepts an explicit `raw_root` or `TINYFAULT_DATA_ROOT`. It rejects raw roots inside the repository and artifact destinations inside raw data. It never downloads data. Bundles expose train/validation/test datasets, split/preprocessing fingerprints, train-only class counts and full metadata. No normalization is fitted at training time.

Reference model definitions remain Phase 3 work. The production CLI now explicitly stops before it could fall through to the synthetic model after loading real data. The training engine, model configurations, device policy and DataLoader behavior were not redesigned. MPS feasibility is future verification; no MPS training claim is made.

## Files created and modified
- Created: `src/tinyfault/datasets/common.py`, `cifar10.py`, `har.py`, `toycar.py`, `mitbih.py`; `scripts/validate_datasets.py`; `tests/test_datasets.py`; this report; 16 JSON manifests under `manifests/phase2/`; ignored validation outputs under `results/phase2/`.
- Modified: `src/tinyfault/datasets/__init__.py` (factory), `src/tinyfault/cli.py` (explicit deferred-model safety stop), `tests/test_config.py` (updated expected dataset-boundary message).
- All pre-existing uncommitted changes retained. Frozen documents, all model YAMLs, dependency files, scientific contract, previous reports/logs/checkpoints, branch and HEAD remain unchanged. No staging, commit, reset, stash or deletion.

## Remaining blockers
1. **M2 Speech Commands V2 PENDING DOWNLOAD.** Its loader is explicitly pending; no substitute data or changed protocol. The frozen silence-ID/hash-offset convention still needs the documented Phase 2 completion when M2 is implemented.
2. **Phase 2 remains OPEN** until M2 preprocessing, official speaker/noise splits and actual-data validation are complete.
3. Real reference architectures and training are not part of this task. CPU/MPS training feasibility, model-count checks and quality thresholds remain future work; no full model training was started.
4. The known private loader RNG discrepancy and NVIDIA cloud verification stay deferred under the user’s revised execution strategy.
