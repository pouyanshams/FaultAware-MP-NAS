# TinyFault — FP32 reference models for fault-aware research

TinyFault builds small FP32 reference models for studying how memory faults affect neural networks on microcontrollers. The pipeline verifies data and splits, trains each configured model deterministically, selects checkpoints by validation performance, evaluates each selected checkpoint once on the test set, and aggregates comparable seeds from Parquet records.

## Completed M1 CIFAR-10 experiment

M1 ResNet8 completed seeds 0–4 on NVIDIA Tesla T4 hardware. Mean validation accuracy was **89.456%** and mean test accuracy was **88.890%**. The [M1 results and restoration guide](results/M1-CIFAR10/README.md) contains the per-seed records, sample standard deviations, provenance, and archive checksum. The complete evidence archive is available in the [M1 CIFAR-10 release](https://github.com/pouyanshams/FaultAware-MP-NAS/releases/tag/m1-cifar10-v1.0.0).

## Run M1 on Kaggle

Open the [executed M1 notebook](kaggle/tinyfault_training.ipynb), attach `pouyanshaams/tinyfault-datasets` and `pouyanshaams/tinyfault-kaggle-source`, and select **GPU T4 ×2**. Run Sections 01–12 to verify the mounted inputs, runtime, and bounded diagnostics. Each training process uses one T4.

Full training is disabled by default. To launch the five-seed campaign, set `RUN_M1_TRAINING = True` and `TRAINING_CONFIRMATION = "TRAIN M1 CIFAR10 SEEDS 0-4"` in Section 13. After completion or a graceful pause, use Sections 14–15 to verify and export the run. Save the output version or download the archive before the temporary Kaggle session ends. The separate [bounded Kaggle preflight notebook](kaggle/tinyfault_kaggle_preflight.ipynb) exercises the legacy isolated Python 3.12.12 / CUDA 12.6 environment. The [five-model notebook](kaggle/tinyfault_five_model_training.ipynb) preserves the earlier multi-model workflow.

## Models and datasets

| Model | Dataset | Validation metric | Frozen config |
|---|---|---|---|
| M1 ResNet8 | CIFAR-10 | Top-1 accuracy | [M1](configs/m1_resnet8.yaml) |
| M2 DS-CNN | Speech Commands V2 (official-data validation pending) | Top-1 accuracy | [M2](configs/m2_dscnn.yaml) |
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

The dry run verifies the configuration and reports the default seed plan, 0–4. A real CLI run requires a read-only dataset root outside the checkout via `--data-root` or `TINYFAULT_DATA_ROOT`. Compare regenerated dataset manifests with the [canonical split and preprocessing records](manifests/phase2/). The [Phase 1 report](docs/phase1-report.md) preserves the earlier environment setup and Docker verification evidence.

Native CPU and `--device mps` are approved for the remaining model campaigns. Select one validated backend and runtime per model cohort. MPS requires a native process with Metal access and CPU fallback and fast math disabled. ToyCar can reuse versioned per-clip features across processes via `--processed-root <cache-directory>`.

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

## Research documentation

| Topic | Authoritative reference |
|---|---|
| Scientific protocol and fixed decisions | [Frozen Phase 0 specification](docs/phase0-spec-v1.md) · [Week 1 plan](docs/week1-plan.md) · [Open specification issues](docs/specification-issues.md) |
| FP32 infrastructure and ARM64 CPU acceptance | [Phase 1 report](docs/phase1-report.md) |
| Dataset validation and split integrity | [Phase 2 report](docs/phase2-report.md) |
| Reference architecture validation | [Phase 3 report](docs/phase3-report.md) |
| Bounded reproducibility and checkpoint tests | [Phase 4 report](docs/phase4-report.md) |
| Remaining campaigns, native benchmarks, and the approved local execution deviation | [Week 1 preparation status](docs/week1-preparation-status.md) |
| Manual M4 production launcher, resume, and verified backups | [Local production runbook](docs/local-fp32-production.md) |
| Speech Commands validation and bounded Kaggle T4 timing | [M2 Kaggle workflow](docs/m2-kaggle-workflow.md) |
| Historical Kaggle migration evidence | [Kaggle migration report](docs/kaggle-migration-report.md) |
| Published M1 campaign | [M1 results and provenance](results/M1-CIFAR10/README.md) · [Repository integration audit](docs/m1-integration-audit.md) |

Keep raw data, local checkpoints, and temporary outputs outside version control. Preserve the frozen specifications and configuration contract when reproducing published results.

## Week 1 — Interim FP32 Progress

The initial FP32 reference campaigns have progressed to **20 of 25 completed seed runs** across the five planned models.

| Model | Dataset | Seeds | Validation Result | Test Result | Status |
|---|---|---:|---:|---:|---|
| M1 ResNet-8 | CIFAR-10 | 5/5 | 89.456% Accuracy | 88.890% Accuracy | Complete |
| M2 DS-CNN | Speech Commands V2 | 0/5 | Pending | Pending | Environment blocked |
| M3 AutoEncoder | ToyCar | 5/5 | 0.83046 ROC-AUC | 0.80948 ROC-AUC | Complete |
| M4 1D-CNN | UCI HAR | 5/5 | 0.96658 Macro-F1 | 0.93217 Macro-F1 | Complete |
| M5 1D-CNN | MIT-BIH | 5/5 | 0.36562 Macro-F1 | 0.36974 Macro-F1 | Complete; stability gate failed |

Validation sample standard deviations are below 0.01 for M1, M3 and M4. M5 exceeded this stability threshold. M3 did not reach its initial 0.85 validation AUC target, but its five-seed campaign and stability criterion are complete.

M2 has not entered training because its T4 diagnostic was blocked during dependency installation, before any optimizer updates.

See the [Week 1 interim results report](docs/week1-interim-results.md) for aggregate statistics, execution details and provenance.
