# Phase 4B — Colab CUDA integration preparation

**Preparation PASS; actual Colab execution NOT RUN. Phase 4 remains OPEN.** This section supersedes the earlier source-plus-CIFAR packaging and Colab instructions in the historical Phase 4A report below. Use `docs/colab-preflight.md` and `colab/tinyfault_cuda_preflight.ipynb`. No CUDA execution, optimizer update, scientific training or remote installation was performed during this stage.

## Phase 4B evidence and validation

- Native suite: **80 tests passed, zero failures, zero skips**, 9.330 seconds (`results/phase4b/local-tests-final.log`). This includes the previous 73 tests and seven transfer/preflight correctness tests. The initial suite log is retained at `results/phase4b/local-tests.log`: its one new test failure exposed macOS `/var` versus `/private/var` temporary-path aliases; normalizing the source root fixed it. Local `pip check` passes (`local-pip-check.txt`).
- Test coverage checks source mutation/missing/extra files, path traversal and symlink rejection, cache/raw/result exclusions, low-space refusal before output creation, failure-evidence retention and refusal to overwrite a previous attempt, explicit CPU rejection as CUDA evidence, and unexecuted notebook code syntax. These are local preparation tests, not simulated GPU acceptance.
- A source-only validation archive was created and extracted into a fresh temporary directory. The notebook's actual B source-integrity cell executed locally against that extraction: all **78 source files** matched byte counts and SHA-256, Git SHA/dirty propagation passed and no raw data/results/checkpoints were included. Evidence: `results/phase4b/transfer-validation.json`. Notebook JSON and every code cell parse; optional nbformat schema validation was NOT RUN because nbformat is not installed. No dependency was installed for document validation.
- The final source snapshot is generated **after this report is finalized**, under `results/phase4b/source-transfer/`; its manifest/checksums are authoritative for that final bundle. The earlier `package-validation/` archive is a preserved test snapshot, not the deployment artifact. Storage is checked before packaging, including a 16 MiB reserve, and the source archive is streamed without a second full temporary copy. Neither raw CIFAR nor any previous experiment artifacts are packaged.
- Actual captured host HEAD remains `81a25f5ca2a9f07e2e7089a3ea9ba7d1c3abe393`, branch `main`, dirty **true**. The manifest includes uncommitted implementation rather than an outdated clean checkout. Each included file has a SHA-256 and size; source verification rejects changed or extra included source. The manifest does not recursively hash itself. No Git staging, commit or history modification was performed.

## Phase 4B execution design

The notebook reserves unique Drive source/checkpoint/result/evidence folders and persists the source archive plus metadata. The six required evidence files are initialized before installation and completed per stage. Source integrity must pass before project code or installation runs. Exact captured host Git identity is passed to existing provenance code. Source, outputs and raw data have separate directories.

The existing cloud files prescribe Python **3.12.12**, Torch **2.10.0** / **cu126**, torchvision **0.25.0**, torchaudio **2.10.0**, PyArrow **22.0.0**, all core/shared pins, and pip **25.3**. The notebook installs an isolated interpreter/venv and invokes it explicitly. Colab's reported Torch 2.14.1+cu130 is not accepted. The bootstrap uv version and each command/exit code are logged; project dependency pins are unchanged. CUDA wheels and installation have not been tested remotely by this agent.

The T4 probe checks Linux x86_64, exact dependencies/pip check, GPU name/capability/VRAM, driver output, CUDA 12.6 build and availability, deterministic settings, FP32 tensors/parameters/gradients, disabled autocast and TF32, and all five real architectures with synthetic CUDA inputs. It makes **zero optimizer steps**. M2 remains synthetic-only. Optional actual CIFAR uses the existing checksum-validated training split/factory and loss; missing data is NOT RUN, never replaced with synthetic evidence.

Checkpoint diagnostics reuse the existing version-1 serializer/CPU-mapped loader and restore a new CUDA model, initial optimizer, scheduler, sampler, generator and training position. They compare provenance, model/output/state, finite CUDA tensors and all Python/NumPy/Torch CPU/CUDA RNG states and next draws. Initial optimizer state is empty apart from parameter groups, since no optimizer step is allowed. This is a CUDA checkpoint serialization/device/RNG round-trip, not interrupted CUDA training. The deferred private DataLoader iterator one-draw discrepancy is unchanged and remains separately documented in Phase 4A.

Persistence checks require mounted Drive under `MyDrive/TinyFault/evidence/phase4/<unique>/`, an fsynced sentinel and a read from a separate process. This tests immediate process-level persistence, not a future Colab session. The notebook retains earlier evidence when installation or later probes fail. A required failure or missing real CIFAR prevents complete GPU acceptance.

## Phase 4B acceptance matrix

| Requirement | Status / actual evidence |
|---|---|
| Existing native CPU foundation/sanity | PASS — prior evidence retained; native suite 80/80 |
| Source-only transfer creation and local SHA-256 verification | PASS — validation archive, all 78 included source files |
| Source integrity on actual Colab copy | NOT RUN |
| Frozen Colab dependency installation / pip check | NOT RUN — exact installation commands prepared |
| NVIDIA Tesla T4 identification | NOT RUN — user reports T4, approximately 15 GB |
| Driver and CUDA compatibility on execution host | NOT RUN — user reports driver 580.82.07, compatibility 13.0 |
| Actual CUDA availability / pinned Torch 2.10.0 and CUDA 12.6 | NOT RUN |
| Strict CUDA FP32, no AMP/autocast/TF32 | NOT RUN |
| M1 CUDA forward/backward | NOT RUN |
| M2 synthetic CUDA forward/backward | NOT RUN |
| M3 CUDA forward/backward | NOT RUN |
| M4 CUDA forward/backward | NOT RUN |
| M5 CUDA forward/backward | NOT RUN |
| Real CIFAR-10 M1 CUDA training-batch probe | NOT RUN — separate optional dataset transfer required |
| CUDA version-1 checkpoint round-trip and RNG restoration | NOT RUN |
| Persistent Drive evidence/checkpoint access | NOT RUN |
| Same-GPU short-run reproducibility / interruption-resume | NOT RUN — not established by serialization preflight |
| Full scientific training and validation quality targets | NOT RUN — explicitly unauthorized |
| Phase 2 Speech Commands V2 | OPEN — pending original dataset/pipeline |

## Phase 4B files and blockers

New files: `scripts/source_transfer.py`, `tests/test_colab_preflight.py`, `colab/tinyfault_cuda_preflight.ipynb`, `docs/colab-preflight.md`. Updated existing files: `scripts/package_colab.py`, `scripts/colab_preflight.py`, `docs/phase4-report.md`. Generated ignored artifacts live only in `results/phase4b/`: native test/pip logs, transfer validation, the preserved test package and final source-only transfer bundle/manifest/checksums. No scientific source/model/configuration/dependency/split file or prior evidence changed in this stage.

Remaining gates: the user must upload the final source/checksum pair, execute the notebook on an actual T4 and return its Drive evidence; separately supply validated CIFAR for the real-data CUDA criterion. No accessible live Colab session was assumed. GPU acceptance and overall Phase 1 GPU acceptance remain open. No datasets were downloaded, no Docker images rebuilt, no cloud resources provisioned, and no Phase 5/full reference training was started.

---

## Historical Phase 4A report (preserved)

# Phase 4 — Training sanity checks and Colab CUDA preparation

4 December 2026. **Local CPU sanity checks PASS with the previously documented private-loader RNG exception. Colab CUDA execution NOT RUN. Phase 2 OPEN: Speech Commands V2 pending.** No full scientific training, quantization, fault injection, NAS, Docker rebuild or cloud provisioning was performed.

## Frozen criteria and controlled overfit results
Frozen Phase 0 section 7 requires augmentation/dropout off, 16 classification samples and loss <1e-3; eight AutoEncoder windows and MSE <1% of their feature variance; at most 2,000 optimizer updates. Actual architectures/losses and frozen optimizer parameters are retained. The diagnostic has no completed dataset epochs: its LR stays at the frozen initial value rather than treating every repeated fixed-batch update as an entire scheduled scientific epoch. No YAML/recipe file was changed.

| Model | Input source | Initial loss | Final loss | Exclusive threshold | Updates | Status |
|---|---|---:|---:|---:|---:|---|
| M1 | training split only | 3.37795687 | 0.000954841613 | 0.001 | 36 | PASS |
| M2 | synthetic | 2.56870627 | 0.000998937991 | 0.001 | 782 | PASS |
| M3 | training split only | 930.298157 | 0.194612816 | 0.195074165 | 1152 | PASS |
| M4 | training split only | 1.93256605 | 0.000996784773 | 0.001 | 450 | PASS |
| M5 | training split only | 2.12293267 | 0.000999587239 | 0.001 | 1451 | PASS |

M3 uses mean per-feature population variance (ddof=0) across the fixed eight windows: **19.507416519231627**, threshold **0.19507416519231627**. This explicitly defined feature-variance interpretation is used instead of inventing a loss-decrease percentage. All input samples are from training only, selected at fixed evenly spaced training indices; exact IDs/window offsets and loss traces are saved. M2 uses seeded synthetic MFCC-shaped tensors and labels; it is not evidence for the missing Speech Commands data.

All five probes have finite FP32 losses and gradients, nonzero parameter changes, and substantial observed loss reductions. Dropout is disabled only on the probe model instances; CIFAR augmentation is disabled only on the local overfit dataset instance. No global dataset configuration or architecture is changed. Each probe stops as soon as the frozen threshold is met; updates do not exceed 2,000. These losses are diagnostics, not validation/test results or quality-target claims.

## Deterministic short real-model runs
- M1 ResNet-8, actual first 512 CIFAR training images, frozen batch size 128, seed 0, one diagnostic epoch / four optimizer updates. CIFAR random augmentation is ON in these short runs, unlike the overfit test.
- Two separate processes build identical initial parameters and use the same source, config, environment, seed and samples. Final model/BN buffers, optimizer, scheduler, sampler, Python/NumPy/Torch CPU RNG, private loader RNG, loss traces, training-only diagnostic metrics, epoch and global step match exactly: **PASS**.
- A separate seed-1 process confirms different initial parameters: **PASS**. The production five-seed protocol and separate optional three-seed protocol remain unchanged.
- Evaluation uses a fixed unaugmented set of 16 training images. The existing engine validation/test callback names are retained, but both diagnostic callbacks explicitly point only to training data; no real validation/test examples receive gradients or supply diagnostic selection results.
- Local FP32 deterministic execution reported no nondeterministic-operation exception. This is native CPU evidence only. The frozen same-GPU reproducibility check is **NOT RUN** on Colab; no cross-device or GPU equivalence claim is made. Empty local CUDA RNG lists are not CUDA verification.

## Interruption and separate-process resume
- Uninterrupted reference: four updates / epoch 1. Interrupted process: pause after optimizer update 2, checkpoint saved at the safe boundary. A separately retained `paused-snapshot.pt` preserves this state before continuation.
- Resume launches a new Python process and uses the original checkpoint/output path. Complete checkpoints and actual Parquet tracking persist across process exit and recreation.
- Exact final model, optimizer, scheduler, sampler position, epoch/global step, Python RNG, NumPy RNG, Torch CPU RNG, source/config identity, and loss/metric traces: **PASS**.
- Private DataLoader RNG exact equality: **FAIL (known separately deferred discrepancy)**. Advancing the uninterrupted private generator by exactly one int64 iterator base-seed draw reproduces the resumed state. No DataLoader fix was made. Timing/run IDs intentionally differ and are not equality criteria.
- Diagnostic records use `is_synthetic=False` because they use real training data, and additionally carry `identity.diagnostic=True`. The scientific aggregator explicitly excludes them. All four diagnostic Parquet outputs aggregate to an empty scientific cohort: **PASS**.

## Narrow integration changes
TrainingSession gained an optional bounded `diagnostic_epochs` argument, visible in diagnostic identity. Only explicitly marked diagnostics may use controlled step interruption on real data. The ordinary recipe epoch budget and ordinary real-training step-limit restriction are unchanged. Existing sampler, DataLoader, checkpoints, resume logic, optimizer/scheduler and Parquet schema are reused unchanged. The aggregator skips diagnostic metadata before cohort construction. Two new focused tests verify budget validation and diagnostic exclusion. No diagnostic flag is exposed in the production training CLI.

## Status matrix

| Criterion | Status |
|---|---|
| Actual-data overfit M1/M3/M4/M5, frozen thresholds | PASS |
| M2 synthetic overfit only | PASS |
| FP32 finite gradients and parameter updates | PASS |
| Identical-seed short CPU runs, all compared states | PASS |
| Different-seed initialization | PASS |
| Actual M1 safe pause and separate-process resume | PASS |
| Global training RNG, optimizer/model/sampler equality | PASS |
| Private loader RNG exact equality after resume | FAIL — known deferred exception |
| Real-model Parquet persistence / diagnostic exclusion | PASS |
| Full test suite | PASS: 73/73; 0 failures, 0 skips |
| Colab exact dependency installation and pip check | NOT RUN; instructions prepared |
| Actual T4 CUDA FP32 execution, real CIFAR batch | NOT RUN; script prepared |
| CUDA checkpoint/output/RNG round trip | NOT RUN; script prepared |
| Same-GPU deterministic short runs | NOT RUN |
| Full scientific reference training / quality targets | NOT RUN |
| Optional local source + CIFAR transfer packaging | FAIL — disk full; incomplete attempt not deployable |

## Colab preparation
See [colab-phase4.md](colab-phase4.md) for executable notebook cells. The inspected cloud requirement files pin Torch **2.10.0**, torchvision **0.25.0**, torchaudio **2.10.0** from the **cu126** index, Python **3.12.12**, PyArrow **22.0.0**, plus existing shared constraints. The reported notebook Torch **2.14.1+cu130** is not accepted. The procedure installs a separate exact Python/venv via uv and runs its Python explicitly in subprocesses, avoiding stale notebook imports. Bootstrap uv is outside the project environment and its version is recorded.

`scripts/colab_preflight.py` checks Linux/x86_64, exact Python/package pins, pip check, actual CUDA 12.6 build, CUDA availability and a T4 name. It records full nvidia-smi driver output, actual VRAM, environment/source identity, FP32/TF32/autocast/deterministic flags, all-five-model finite forward/backward, an actual CIFAR M1 batch and a saved/reloaded CUDA checkpoint. Model/output state and CUDA/CPU RNG round-trip are checked. The preflight makes no optimizer update; M2 and other non-M1 GPU probes are explicitly synthetic shape checks. It is syntax-checked locally, not CUDA-executed.

`scripts/package_colab.py` snapshots current tracked and untracked nonignored source with actual host HEAD/dirty status, file inventory and SHA-256 checksums. No clean checkout omits current changes. Only CIFAR raw files are packaged for the required M1 preflight; no other raw datasets are uploaded. Archive/file hashes are checked after transfer; host Git identity is provided through the snapshot environment. Source is deployed as an archive, without another clone or local Git-history modification. The user must run the provided cells and return actual evidence before CUDA can be marked PASS.

## Commands and evidence

```bash
PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR=/tmp/tinyfault-numba \
/Users/pouyanshams/miniconda3/envs/mlenv/bin/python scripts/training_sanity.py \
  --raw-root /Users/pouyanshams/Desktop/tinyfault-datasets \
  --output results/phase4/sanity-20261204
/Users/pouyanshams/miniconda3/envs/mlenv/bin/python -m unittest discover -s tests -v
```

Evidence is isolated under `results/phase4/sanity-20261204/`: five `overfit-M*.json` traces and sample identities; `determinism.json`; `resume.json`; `summary.json`; baseline/repeat/different-seed/resumed checkpoints, Parquet, identities and event logs; preserved paused snapshot; `execution.log`; `tests.log`; environment/provenance metadata. The parent refuses an existing output directory. Original child process logs are retained. PyArrow emits sandbox-limited sysctl CPU-cache-query warnings, but actual Parquet reads/writes and all tests pass.

Final suite: **73 passed, 0 failures, 0 skips, 9.077 seconds**. This includes all 71 existing tests plus two diagnostic-specific tests. Syntax compilation and git diff whitespace checks pass. No dependency pins, raw data, split files, frozen scientific documents or previous reports/evidence/checkpoints were changed. Git HEAD and existing index remain unchanged.

## Files and remaining gates

**Packaging storage blocker:** The optional transfer packaging attempt exited 1 with `OSError: [Errno 28] No space left on device` while creating CIFAR's archive. The source archive/manifest from that incomplete attempt are retained, but do not constitute a complete or current deployment bundle; archive checksums were not produced. Only the incomplete 29,266,290-byte CIFAR transfer file created by that attempt was removed to recover space. No raw dataset, checkpoint, log or previous evidence was deleted. The filesystem reported approximately 144 MiB available afterward and may change with the ongoing download. Do not retry until space is available; use the new destination in the Colab instructions. The packaging script now checks space before writing. CPU results are unaffected and Colab remains NOT RUN.
- Created: `scripts/training_sanity.py`, `scripts/colab_preflight.py`, `scripts/package_colab.py`, `tests/test_sanity.py`, `docs/colab-phase4.md`, this report, and isolated ignored Phase 4 evidence/package artifacts.
- Modified narrowly: `src/tinyfault/training/engine.py`, `src/tinyfault/evaluation/aggregate.py`.
- Phase 2 remains OPEN pending original Speech Commands V2 pipeline and validation. Native CPU sanity checks pass with the explicit private-loader RNG exception; actual Colab CUDA installation/execution/checkpoint and same-GPU repeatability remain NOT RUN.
- Stop here. Full 25-run reference training (or approved separate 15-run fallback) requires further authorization. No quantization, fault injection, sensitivity analysis or NAS was started.
