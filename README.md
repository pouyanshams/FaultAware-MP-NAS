# TinyFault — FP32 reference models for fault-aware research

TinyFault builds small FP32 reference models for studying how memory faults affect neural networks on microcontrollers. The pipeline verifies data and splits, trains each configured model deterministically, selects checkpoints by validation performance, evaluates each selected checkpoint once on the test set, and aggregates comparable seeds from Parquet records.

## Week 1 FP32 reference results

Week 1 records 25 FP32 runs across five models and five seeds per model. The record includes the completed Speech Commands V2 campaign, per-seed validation and test metrics, training durations, and sample statistics generated from the original Parquet records. [Week 1 results](docs/week1-results.md) · [Consolidated JSON](results/week1/summary.json) · [Consolidated Parquet](results/week1/summary.parquet)

Reproduce the table and check the published split fingerprints from the repository root with the pinned analysis environment.

```bash
python scripts/week1_results.py
python scripts/week1_results.py --table seeds
python scripts/week1_datasets.py
shasum -a 256 -c results/week1/SHA256SUMS.txt
```

## Week 2 five-seed quantization and fault sensitivity

The final M2 Speech Commands V2 and M4 UCI HAR study verifies **160 QAT runs and 160 independent numerical comparisons**, covering 16 quantization profiles and five paired seeds per model. The logical-bit software campaign records **7,200 fault trials and 691,200 sample-trial predictions**. At BER 10⁻³, the largest five-seed mean activation-associated Macro-F1 losses were **84.98 pp for M2 A16** and **4.61 pp for M4 Joint4**. M2 A4 and Joint4 also had substantial losses under clean evaluation. Deployment compatibility remains unverified for the 16 extended profiles.

[Final report and per-seed tables](results/week2-five-seed/REPORT_EVIDENCE_EN.md) · [Fault figures](results/week2-five-seed/figures/) · [Matched comparison](results/week2-five-seed/cross-model-comparison.md) · [Reproduction](results/week2-five-seed/reproduction.md)

| Research phase | Where to start |
| --- | --- |
| Week 1 · FP32 references | [Documentation and metrics](docs/week1-results.md) |
| Week 2 · QAT and logical faults | [Five-seed release](results/week2-five-seed/REPORT_EVIDENCE_EN.md) · [Historical four-seed pilot](results/week2-m2-four-seed-fault-pilot/executive-summary.md) |
| Week 3 · Layer and bit sensitivity | Planned inference-only work. Week 3 results are outside this release. |

## Run M1 on Kaggle

Open the [executed M1 notebook](kaggle/tinyfault_training.ipynb), attach `pouyanshaams/tinyfault-datasets` and `pouyanshaams/tinyfault-kaggle-source`, and select **GPU T4 ×2**. Run Sections 01–12 to verify the mounted inputs, runtime, and bounded diagnostics. Each training process uses one T4.

Full training is disabled by default. To launch the five-seed campaign, set `RUN_M1_TRAINING = True` and `TRAINING_CONFIRMATION = "TRAIN M1 CIFAR10 SEEDS 0-4"` in Section 13. After completion or a graceful pause, use Sections 14–15 to verify and export the run. Save the output version or download the archive before the temporary Kaggle session ends. The separate [bounded Kaggle preflight notebook](kaggle/tinyfault_kaggle_preflight.ipynb) exercises the legacy isolated Python 3.12.12 / CUDA 12.6 environment. The [five-model notebook](kaggle/tinyfault_five_model_training.ipynb) preserves the earlier multi-model workflow.

## Models and datasets

| Model | Dataset | Validation metric | Frozen config |
|---|---|---|---|
| M1 ResNet8 | CIFAR-10 | Top-1 accuracy | [M1](configs/m1_resnet8.yaml) |
| M2 DS-CNN | Speech Commands V2 | Top-1 accuracy | [M2](configs/m2_dscnn.yaml) |
| M3 fully connected autoencoder | ToyCar | Mean per-machine ROC-AUC | [M3](configs/m3_autoencoder.yaml) |
| M4 1D CNN | UCI HAR | Six-class macro-F1 | [M4](configs/m4_har_cnn.yaml) |
| M5 1D CNN | MIT-BIH Arrhythmia | N/S/V/F macro-F1 | [M5](configs/m5_mitbih_cnn.yaml) |

## Local setup and verification

Run from the repository root. The [native environment](environment.yml) pins Python 3.12.12. These commands exercise CPU checks and the test suite.

```bash
conda env create -f environment.yml
conda activate tinyfault
python -m pip install setuptools==80.9.0 wheel==0.45.1
```

On macOS, install the packages in [requirements/local.txt](requirements/local.txt).

```bash
python -m pip install -r requirements/local.txt
```

On Linux CPU, select the CPU Torch wheels first.

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cpu -c requirements/constraints.txt
```

Then install the repository and the dependencies used by its dataset tests. The strict verifier checks the environment and executes the suite with no skips allowed.

```bash
python -m pip install -r requirements/data-phase2.txt
python -m pip install --no-deps --no-build-isolation -e .
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/verify_phase1.py --device cpu
python train.py --config configs/m1_resnet8.yaml --dry-run
```

The dry run verifies the configuration and reports the default seed plan, 0–4. A real CLI run requires a read-only dataset root outside the checkout via `--data-root` or `TINYFAULT_DATA_ROOT`. Compare regenerated dataset manifests with the [canonical split and preprocessing records](docs/dataset-documentation.md). The [Phase 1 report](docs/phase1-report.md) preserves the earlier environment setup and Docker verification evidence.

M1 and M2 ran on Kaggle Tesla T4. M3 ran on Apple M4 CPU, and M4 and M5 ran on Apple M4 MPS. The seeds of each model share one recorded environment identity. MPS requires a native process with Metal access and CPU fallback and fast math disabled. ToyCar can reuse versioned per-clip features across processes via `--processed-root <cache-directory>`.

Validate an extracted Speech Commands v0.02 corpus before starting M2. The command accepts either the extraction root or a parent containing a `speech_commands_v0.02` or `Speech_Commands_V2` directory.

```bash
python scripts/validate_datasets.py --models m2_dscnn \
  --raw-root /path/to/dataset-root \
  --manifest-root /path/to/diagnostics/manifests \
  --output /path/to/diagnostics/speech-commands-validation.json
```

### Explicit synthetic smoke test

This tests the checkpoint and Parquet workflow with a small synthetic fixture excluded from benchmark aggregation. Run both commands against the same fresh output directory and substitute the run ID printed by the first command.

```bash
out=$(mktemp -d)
python train.py --config configs/m1_resnet8.yaml --seed 0 --device cpu \
  --smoke-test --stop-after-steps 1 --output-root "$out"
python train.py --config configs/m1_resnet8.yaml --seed 0 --device cpu \
  --smoke-test --resume "$out/checkpoints/ACTUAL_RUN_ID/last.pt" --output-root "$out"
```

For real runs the engine saves at 600-second safe optimizer boundaries and at additional epoch, best-checkpoint, and pause boundaries. Resume from a trusted `last.pt` with matching configuration, data, source, and environment. The CLI writes event logs under `logs/<run_id>/` and records runs in `results/experiments.parquet` under the run root. [The aggregation script](scripts/aggregate.py) requires a complete compatible seed cohort and reports sample statistics with `ddof=1`.

## Publication references

| Topic | Reference |
|---|---|
| Datasets, preprocessing, and split files | [Dataset documentation](docs/dataset-documentation.md) |
| Architectures, tensor dimensions, parameters, and MACs | [Model complexity](docs/model-complexity.md) |
| Training, evaluation, and results | [Week 1 results](docs/week1-results.md) |
| Runtime, source, checkpoint recovery, and archive receipts | [Reproducibility](docs/reproducibility.md) |
| Frozen protocol | [Phase 0 specification](docs/phase0-spec-v1.md) |
| Kaggle archive references | [M1 archived release](https://github.com/pouyanshams/FaultAware-MP-NAS/releases/tag/m1-cifar10-v1.0.0) · [M2 archived output, version 2](https://www.kaggle.com/code/pouyanshaams/tinyfault-m2-fp32-production-20261211/output?scriptVersionId=380995308) |

Keep raw data, local checkpoints, and temporary outputs outside version control. Preserve the frozen specifications and configuration contract when reproducing published results.
