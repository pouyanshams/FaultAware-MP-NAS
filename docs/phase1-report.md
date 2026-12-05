# Phase 1 implementation and verification report

## Phase 1B CPU acceptance audit — 4 December 2026

**Recorded ARM64 CPU workflow: PASS under the existing acceptance criteria. Overall Phase 1: OPEN until NVIDIA cloud GPU verification is completed and reviewed.** An additional direct audit found that private DataLoader `loader_rng` states differ between the final baseline and resumed checkpoints. Python, NumPy and Torch training RNG states are exactly equal. Consequently, complete equality of every saved RNG field is **FAIL**; the successful workflow must not be described as whole-checkpoint equality.

This is the current official report. Findings below use the complete existing `results/docker-phase1b/host-evidence-cpu.json`, all 21 associated logs, persisted checkpoints, identities, configuration/environment metadata, test ledgers, event traces and Parquet file structure. No training was run for this audit. No dependency, model configuration, scientific specification, source implementation, Git index or Git history was changed. README and report documentation were updated; a documentation evidence snapshot was added.

The audit snapshot [phase1b-cpu-acceptance.json](phase1b-cpu-acceptance.json) retains the full original host evidence and all 21 log contents, their SHA-256 hashes, dependency checks, image inspections, comparison results, 40 artifact hashes and the pre-edit tracked/untracked inventory. It supplements the original artifacts without replacing them. Hashes attest the bytes read at audit time, not an external signature or independently authenticated execution.

### Execution evidence and acceptance matrix

The original CPU workflow ran on 4 December 2026 from `13:12:53.207367` to `13:19:24.778883` UTC (`16:42:53`–`16:49:24` Asia/Tehran). It records `passed=true`, `gpu_verified=false`. Root and HEAD match this checkout: `/Users/pouyanshams/Desktop/tinyfault`, `81a25f5ca2a9f07e2e7089a3ea9ba7d1c3abe393`. The executed checkout was dirty, correctly recorded as `true`.

| Criterion | Status | Evidence and scope |
|---|---|---|
| Complete recorded command sequence and exit codes | PASS | 21 commands, each exit 0; all referenced logs exist and were read, including the empty successful Compose-config log |
| ARM64 CPU image build | PASS | `cpu-09.log` completes export; `cpu-10.log` records Linux/arm64; preflight reports aarch64 |
| Python 3.12.12 | PASS | Build assertion, runtime environment and strict preflight agree |
| PyTorch / torchvision / torchaudio pins | PASS | 2.10.0+cpu / 0.25.0+cpu / 2.10.0+cpu; CPU local-version suffix is consistent with the existing == pins |
| PyArrow and all installed core/shared/build-tool pins | PASS | PyArrow 22.0.0; complete freeze checked against core, constraints and local requirements; `pip check` succeeds |
| Base digest and recorded local CPU image identity | PASS | Exact identities below; CPU build uses verified cached base tag with `--pull=false` |
| Published CPU registry RepoDigest | NOT VERIFIED | Recorded `RepoDigests=[]`; this local image has no recorded published registry digest |
| Fresh live Docker inspection during this audit | NOT VERIFIED | Attempted read-only inspect exits 1: Docker API socket permission denied; recorded execution evidence remains available |
| Strict CPU FP32 / AMP and TF32 policy | PASS | Actual FP32 matmul/backward, policy tests, source inspection and finite FP32 saved model/optimizer tensors |
| All 51 tests with no failures or skips | PASS | `cpu-14.log`: 51/51 in 6.551 s; strict `cpu-15.log`: 51/51 in 6.411 s; both end with unqualified `OK` |
| All three actual Parquet integration tests | PASS | Round-trip/idempotence, five-seed aggregation and session pause/resume each report `ok` in both suites |
| Uninterrupted synthetic run | PASS | Complete baseline, 2 synthetic epochs, 4 optimizer steps; persisted checkpoint and event trace |
| Interrupted run and safe paused checkpoint | PASS | `cpu-17/18.log`: paused at step 1; verification asserts epoch 0 and sampler cursor 1; paused event persists |
| Re-read original paused checkpoint now | NOT VERIFIED | Normal continuation replaced `last.pt` with the completed checkpoint; no separately retained paused binary |
| Resume in separate container | PASS | Different recorded container names for baseline, pause and resume; same resumed run ID, final status complete |
| Final model / optimizer / scheduler / sampler equality | PASS | Direct nested comparisons of existing `last.pt` files, tensor dtype and exact value equality; also original complete checker |
| Python / NumPy / Torch CPU training RNG equality | PASS | Direct final checkpoint comparison; Torch CUDA RNG lists both empty, which does not verify CUDA |
| Private DataLoader generator equality (`loader_rng`) | FAIL | Two bytes differ; resumed generator equals baseline after one extra int64 base-seed draw; disclosed below |
| Metrics, epoch, steps and best epoch equality | PASS | Exact equality; step/epoch loss and validation traces also match |
| Test-once behavior | PASS | Existing suite passes; each persisted ledger is complete and matches its checkpoint test metric |
| Persisted Parquet physical integrity | PASS | Both files: 26,011 bytes, `PAR1` header/footer, bounded 13,024-byte footer; original PyArrow readers succeed for resumed state |
| Resumed Parquet status / synthetic flag / aggregation exclusion | PASS | Original paused and complete checkers decode the table and assert one synthetic row, matching status, and final `aggregate_records(rows)==[]`; three integration tests pass |
| Fresh full Parquet decoding in this audit | NOT VERIFIED | Host reader lacks PyArrow; current Docker access is denied. Physical checks supplement the original actual PyArrow read evidence; they do not replace a full decode |
| Git SHA and dirty-state provenance | PASS | Host evidence, original Git logs, build arguments, image labels/environment, both checkpoint identities and current Git agree |
| Actual executed scientific/source fingerprint | PASS | Both checkpoint identities equal fresh current computation: `bf11067bcd2c7f385213c900332c40ff26aa2edebb4c98c5b8ef59ddaf6a9d25` |
| Complete executed scripts/tests/Docker recipe attestation | NOT VERIFIED | Existing fingerprint excludes those paths; audit hashes their current bytes, but original execution did not record their per-file hashes |
| Frozen Phase 0 / Week 1 checksums | PASS | Current bytes, contract and original execution evidence agree; both files unchanged from HEAD |
| Dependency files and all model configurations unchanged | PASS | Compared against HEAD byte-for-byte, including Python/environment pins, pyproject and scientific contract |
| Tracked/untracked inventory and duplicate report investigation | PASS | 61 tracked files and 9 untracked files before documentation edit; details below |
| Official report, evidence snapshot and proposed commit scope | PASS | Documentation prepared; no staging or commit performed |
| NVIDIA cloud GPU verification | NOT VERIFIED | No GPU build/hardware/FP32/persistence evidence; required before overall Phase 1 acceptance |

### Image and dependency identity

- Base RepoDigest: `python@sha256:f3fa41d74a768c2fce8016b98c191ae8c1bacd8f1152870a3f9f87d350920b7c`.
- Recorded base image ID: `sha256:2e632a587c426fd1044cd2f5caac653d6586a9ead8022d37da43e53dc767b3f8`.
- Recorded CPU image ID: `sha256:b8e7107a013b66f04d64bac84decbdbd991b46e9852220ff8f367afca80fce8f`. Build export and image inspection agree. This local ID is not a registry RepoDigest.
- Image OS/architecture: Linux/arm64. Docker client/server: 29.4.3; Docker Desktop 4.73.0; Compose v5.1.3, from original successful logs.
- Runtime: Python 3.12.12; torch 2.10.0+cpu; torchvision 0.25.0+cpu; torchaudio 2.10.0+cpu; NumPy 2.3.4; PyYAML 6.0.3; PyArrow 22.0.0; FileLock 3.21.2.
- Shared/build pins: typing_extensions 4.15.0, fsspec 2026.2.0, Jinja2 3.1.6, networkx 3.6.1, sympy 1.14.0, mpmath 1.3.0, MarkupSafe 3.0.3, pillow 12.0.0, setuptools 80.9.0, wheel 0.45.1, pip 25.3. Every installed applicable pin matches. Optional Phase 2 loader and Ruff packages are not installed by this CPU recipe; no installation claim is made for them.
- Environment ID: `ed133186da3ed87f396cccb3fccc18816121443110b03d2361ec293ee0479f18`; recomputed from stored environment fields and matched to both checkpoint identities.
- CUDA build is null, CUDA unavailable, and no CUDA device is reported. CPU success provides no NVIDIA execution evidence.

The build first selected newer unpinned NumPy/FileLock transitives while installing Torch, then installed the exact existing core pins. The final freeze and strict preflight confirm the required versions. This is unnecessary build download work, not a final pin violation; no recipe was changed during this audit.

`cpu-12.log` contains an `ERROR`/warning from pip's editable-source Git discovery because Git was removed from the CPU image. That command still exits 0 and lists all package versions plus `-e /app`; source identity is separately supplied and verified. `capture_environment.py` only stores freeze stderr on nonzero exit, so `pip_freeze_error=null` does not prove stderr was empty. These limitations are retained in the snapshot. The build records creation of `/opt/tinyfault-installed-freeze.txt` and `/opt/tinyfault-dpkg.txt`; their current image contents were not re-extracted because Docker access is denied.

### Recorded commands

Each row corresponds to `results/docker-phase1b/cpu-NN.log`. Full exact argument arrays, including build arguments and resume path, are preserved in the snapshot and original host evidence. Here `container` means `docker compose --profile gpu run --rm --no-deps cpu`; the profile enables configuration availability and does not run the GPU service.

| Log | Command | Recorded exit |
|---|---|---:|
| 01 | `git rev-parse --show-toplevel` | 0 |
| 02 | `git rev-parse HEAD` | 0 |
| 03 | `git status --porcelain` | 0 |
| 04 | `git log -1 --oneline` | 0 |
| 05 | `docker version` | 0 |
| 06 | `docker compose version` | 0 |
| 07 | `docker compose --profile gpu config --quiet` | 0 |
| 08 | `docker image inspect python:3.12.12-slim` | 0 |
| 09 | ARM64 `docker build --pull=false`, CPU Dockerfile, verified cached base and host Git build arguments | 0 |
| 10 | `docker image inspect tinyfault:phase1b-cpu` | 0 |
| 11 | container `python -m pip check` | 0 |
| 12 | container `python -m pip freeze --all` | 0 |
| 13 | container environment capture to `/output/environment.json` | 0 |
| 14 | container `python -m unittest discover -s tests -v` | 0 |
| 15 | container `python scripts/verify_phase1.py --device cpu` | 0 |
| 16 | container synthetic baseline, M1 config, seed 0, CPU | 0 |
| 17 | container synthetic interrupted run with `--stop-after-steps 1` | 0 |
| 18 | container `python scripts/docker_resume_check.py paused` | 0 |
| 19 | container synthetic resume using the original `/output/resumed/.../last.pt` | 0 |
| 20 | container `python scripts/docker_resume_check.py complete` | 0 |
| 21 | container Python compileall for src/scripts/tests/train.py, cache redirected to `/tmp` | 0 |

The audit checked every recorded zero exit against its log and expected output. Exit codes remain the original orchestrator's records; the audit does not claim independent retrospective process exit recovery. Per-container image inspections were not retained, so exact immutable image linkage for each disposed container is not independently attested beyond Compose's image selection and the original image inspect.

### Persisted checkpoint equivalence and RNG finding

Baseline: `M1-s0-87a8c0bd20c4`; resumed: `M1-s0-22bc503c9ae1`. Both final checkpoints have epoch 2, step 4, best epoch 2, validation metric `0.6666666865348816`, test metric `0.699999988079071`, and status complete. These are synthetic fixture values, not benchmark results. Run IDs and measured elapsed seconds differ by design; complete binary/checkpoint equality is not an acceptance criterion.

The audit loaded the existing local checkpoints with the already installed host Python 3.12.12 / Torch 2.10.0, without running a training session. Exact model, optimizer momentum/parameter groups, scheduler, sampler, config, identity and training RNG comparison passes. All 16 floating model/optimizer tensors inspected across the two final checkpoints are finite FP32. Global RNG equality was checked for Python state, NumPy array/state and Torch CPU state. CUDA lists are empty on both sides.

Private `loader_rng` equality fails. A local generator initialized from baseline's saved state, advanced by exactly one `torch.empty((), dtype=torch.int64).random_(generator=g)` draw, matches the resumed saved state. PyTorch DataLoader draws this private base seed when creating an iterator; the extra resumed iterator explains the difference. Existing execution explicitly enforces `num_workers=0`, uses a separate deterministic sampler and protects the global training RNG from iterator creation. The matching global RNG, stochastic-resume unit test and exact parameter/metric/loss traces support the current acceptance scope. This does not establish exact private-generator continuation for future worker-based loaders.

Neither the existing resume script nor unit-test equality loop compares `loader_rng` or the whole RNG dictionary. This audit adds direct comparison evidence without changing the engine or acceptance implementation. If final CPU acceptance is defined to require equality of **every** saved RNG field, that broader criterion remains **FAIL** and requires a separately reviewed implementation change and new evidence. Under the existing model/optimizer/scheduler/sampler/metric acceptance criteria, the CPU workflow is **PASS**.

### Provenance and frozen documents

Both checkpoint identities record the actual dirty working-source digest and correct host SHA. Fresh `code_info()` matches both identities exactly. Git status at audit start also matches the original execution's porcelain log exactly. The report/README edits and new JSON snapshot do not enter the existing source fingerprint, so the executed scientific/source identity remains unchanged after documentation updates.

The fingerprint covers train.py, pyproject.toml, src Python/JSON, configs YAML, requirements TXT and the two frozen documents. It excludes README/report text, scripts, tests and Docker definitions. The snapshot inventories current script/test/Docker hashes, but this cannot retroactively attest their execution-time bytes. Environment-supplied SHA/dirty values are metadata, not signatures; stale values are possible if a bind-mounted checkout changes after image build. For this recorded run, checkpoint source hashes and current host Git/source checks agree.

| Frozen document | SHA-256 (current = contract = execution evidence) |
|---|---|
| `docs/phase0-spec-v1.md` | `81786612d3c25486c4ec4a85a3de217e8ad6fe7903d9cd413b55076422190724` |
| `docs/week1-plan.md` | `ec0ea2b3457a007b2fb3e214b42a187182c5e2c5586652b4355419659c156721` |

### File review and duplicate reports

Before edits, all 61 tracked files were hashed and compared with HEAD: 58 unchanged; only README.md, docs/phase1-report.md and src/tinyfault/utils/provenance.py modified. All 9 nonignored untracked files were inventoried and reviewed, including Dockerfiles, Compose, ignore rules, both Docker scripts, both historical evidence text files and the root report. All tracked Python files plus both untracked Docker scripts parsed successfully. The new snapshot contains the exact pre-edit inventory and hashes. Ignored run evidence was inspected separately; frozen specifications/configs/requirements remain byte-identical to HEAD.

`phase1-report.md` at root was untracked and byte-identical to the tracked official `docs/phase1-report.md` before this audit: 20,775 bytes, SHA-256 `49a5dccb2057912821b4fbd4b4f7b2ff79a7451bc0166ebb45295e0572fb121d`. README already points to the docs report. The root file is retained unchanged as a historical duplicate and excluded from the proposed commit; its creation origin cannot be determined from Git because it is untracked. It is now stale by design, and the docs report is authoritative. Nothing was deleted.

The existing `docs/phase1b-command-log.txt` and `docs/phase1b-host-test-output.txt` are historical evidence of the earlier socket-blocked attempt and 48-pass/3-skip host run. They are retained without overwriting. Their failures do not describe the later successful Docker run. The old report sections below are likewise explicitly historical.

### Exact proposed final commit scope (not staged or committed)

| File | Intended content |
|---|---|
| `.dockerignore` | Existing build-context exclusions |
| `Dockerfile.cpu` | Existing verified ARM64 Git-free CPU recipe and host provenance metadata |
| `Dockerfile.gpu` | Prepared cloud recipe only; not verified |
| `compose.yaml` | Existing platforms and persistent read-only-source/output mounts |
| `scripts/docker_phase1b.py` | Existing host-orchestrated build/verification workflow |
| `scripts/docker_resume_check.py` | Existing Parquet and checkpoint acceptance checker |
| `src/tinyfault/utils/provenance.py` | Existing environment provenance with local Git fallback |
| `README.md` | Updated CPU result, Git-free recipe and audit limitations |
| `docs/phase1-report.md` | This official audit plus retained historical report |
| `docs/phase1b-cpu-acceptance.json` | Full audited execution logs and structured evidence snapshot |
| `docs/phase1b-command-log.txt` | Retained earlier attempt evidence |
| `docs/phase1b-host-test-output.txt` | Retained earlier native-host test evidence |

Proposed commit message: `Record verified ARM64 CPU Phase 1B workflow and audit limitations`.

Excluded: root historical duplicate `phase1-report.md`; ignored results/checkpoints, data, caches and secrets; unchanged scientific/config/dependency files. The snapshot preserves reviewable logs/hashes while original binaries and experiment artifacts remain untouched in place. No `git add`, commit, reset, rebase or history change was performed.

### Remaining blockers and boundaries

1. **Overall Phase 1 acceptance is OPEN:** intended NVIDIA Linux x86_64 GPU build/execution, actual CUDA FP32 operation, no-skip tests and persistent-volume synthetic resume must still be verified and reviewed.
2. **Expanded all-RNG equality is FAIL:** private loader generator differs as detailed above. Current CPU workflow acceptance passes its existing criteria; a broader all-state guarantee must not be claimed.
3. Live image inspection, fresh full Parquet decoding, extraction of image OS-package inventory, and complete execution-time script/test/Docker attestation are **NOT VERIFIED** in this audit. Existing recorded checks are distinguished from those unavailable independent checks.

No Phase 2 work, dataset download, real architecture implementation or actual model training was started. Nothing in this CPU audit authorizes closing overall Phase 1 or beginning the next phase.

## Historical report — superseded by the CPU audit above

The following text is retained from the earlier 1 December attempt. Its references to a blocked CPU build, missing host PyArrow and pending CPU verification describe that historical attempt only, not current CPU status.

Date: 1 December 2026. **Historical status: Phase 1 remained OPEN; CPU image build/verification was blocked by the earlier task's Docker socket permissions.**

The repository is `tinyfault/`. Every source file listed below was created for this phase, including unchanged copies of the two authoritative documents. The pre-existing `phase0-spec-v1.md` in the parent workspace was not modified. No external repository was pushed, no raw dataset was downloaded, no real architecture was implemented and no full training/quantization/fault-injection run was started.

## Phase 1B Docker update — 1 December 2026

This update was the status of the earlier attempt. The original implementation evidence below is retained as historical evidence, not proof of the later successful Docker execution.

### Before changes

- Exact current directory and `git rev-parse --show-toplevel`: `/Users/pouyanshams/Desktop/tinyfault`.
- Initial `git status --short`: empty (clean). Latest commit: `81a25f5 Record GPU hardware provenance and final verification evidence`. No commit, reset, rebase or history modification was performed.
- Temporary file creation/write/deletion in the project root: passed; no existing project file was altered by that permission check.
- Inspected `.python-version`, `environment.yml`, `pyproject.toml` and all six `requirements/*.txt` files, as well as preflight/verification scripts, scientific contract, configuration enforcement, training CLI, checkpoint tests and all three existing Parquet integration tests. No Docker or Compose environment files existed before this change.
- Scientific source verification (before changes and reconfirmed afterward):

| Document | Actual SHA-256 | Result |
|---|---|---|
| `docs/phase0-spec-v1.md` | `81786612d3c25486c4ec4a85a3de217e8ad6fe7903d9cd413b55076422190724` | Matches contract |
| `docs/week1-plan.md` | `ec0ea2b3457a007b2fb3e214b42a187182c5e2c5586652b4355419659c156721` | Matches contract |

### Prepared implementation

- `Dockerfile.cpu`: Linux ARM64 CPU, exact Python base digest by default, Python 3.12.12 assertion, pip 25.3/build-tool pins, official CPU Torch wheels with existing constraints, exact core pins including PyArrow 22.0.0, `pip check`, installed freeze and OS package inventory. No CUDA runtime in the CPU image is allowed by its build assertion.
- `Dockerfile.gpu`: intended NVIDIA Linux x86_64 cloud environment, existing cu126 wheel recipe, Python/PyArrow/CUDA-build assertions. No GPU hardware verification is implied by a wheel import or build-time assertion. This file was not built on the Mac.
- `compose.yaml`: explicit ARM64/amd64 platforms, GPU profile with GPU reservation, deterministic environment, read-only checkout plus persistent writable output mount. Actual Git metadata is available through the checkout mount; the build context excludes `.git`. Git trusts the explicit `/app` mount for ownership mapping.
- `.dockerignore`: excludes data, environments, Git metadata, build products, checkpoints, results, logs and secrets.
- `scripts/docker_phase1b.py`: host workflow recording each attempted command, output, exit code and final success flag. Before building, it verifies the already downloaded base tag’s digest/architecture. It builds with the cached tag and `--pull=false`; default direct Dockerfile builds retain the digest reference. It runs pip checks/freeze, environment capture, all existing tests, strict verification and separate-container synthetic baseline/pause/resume/check stages. GPU mode is refused on this Mac.
- `scripts/docker_resume_check.py`: checks actual Parquet format/status and checkpoint position/provenance; compares resumed model, optimizer, scheduler, sampler, steps and metrics with the uninterrupted synthetic baseline; confirms synthetic rows do not aggregate into benchmark results. This new Parquet check is prepared but has not executed here.

These recipes preserve every existing dependency/environment file and all scientific source/config/contract files byte-for-byte. They pin the Python base and existing scientific dependencies; Debian packages and the wheel-selected transitive dependency graph are not a fully hash-locked offline distribution. Retain the built image, actual image ID, pip freeze and `/opt/tinyfault-dpkg.txt` once a build succeeds. No new image identity is available from this attempt.

### Dependency and image evidence

| Component | Required Docker recipe | Actually observed in host test environment |
|---|---|---|
| Python | 3.12.12 | 3.12.12 |
| pip | 25.3 | 25.3 |
| setuptools / wheel | 80.9.0 / 0.45.1 | 80.9.0 / 0.45.1 |
| torch / torchvision / torchaudio | 2.10.0 / 0.25.0 / 2.10.0 | 2.10.0 / 0.25.0 / 2.10.0 |
| NumPy | 2.3.4 | 2.3.4 |
| PyYAML | 6.0.3 | 6.0.3 |
| FileLock | 3.21.2 | 3.21.2 |
| PyArrow | **22.0.0** | **Absent** |
| CUDA | CPU: none; cloud: cu126 | Unavailable on Mac |

Existing shared constraints remain: typing_extensions 4.15.0, fsspec 2026.2.0, Jinja2 3.1.6, networkx 3.6.1, sympy 1.14.0, mpmath 1.3.0, MarkupSafe 3.0.3 and pillow 12.0.0 (plus the build-tool pins above). Optional future-loader pins remain scipy 1.16.3, librosa 0.11.0, soundfile 0.13.1 and wfdb 4.3.0; they are not installed by these Docker recipes. Optional Ruff remains 0.15.17. None of these versions was changed.

- Docker CLI observed: **29.4.3**, darwin/arm64, context `desktop-linux`. Docker server version could not be independently read by this task.
- Docker Compose observed: **v5.1.3**; full CPU/GPU Compose configuration validates with exit 0 without accessing the daemon.
- User-reported downloaded Python base digest, also used in the recipes: `sha256:f3fa41d74a768c2fce8016b98c191ae8c1bacd8f1152870a3f9f87d350920b7c`. The user independently confirmed Python/pip/PyPI execution and PyArrow wheel availability inside Docker. This task could not re-inspect the digest because access to the Docker API socket is denied.
- CPU image ID / registry RepoDigest: **not produced**. GPU image ID / digest: **not produced; build not attempted**. A local build may have an image ID without any registry RepoDigest; the workflow captures the actual distinction.

### Commands and actual outcomes

[Command output and exit codes](phase1b-command-log.txt) and [full new host unittest output](phase1b-host-test-output.txt) are retained. The host workflow’s failed attempt is additionally recorded under `results/docker-phase1b/host-evidence-cpu.json` with individual logs; those runtime artifacts are intentionally Git-ignored.

| Command / check | Actual result in this continuation |
|---|---|
| `pwd`, `git rev-parse --show-toplevel`, initial `git status --short`, `git log -1 --oneline` | Exact requested root, clean initial tree, HEAD `81a25f5` |
| Temporary create/write/delete and SHA-256 verification against `spec_contract.json` | Passed |
| `docker version` | CLI 29.4.3 observed; exit 1 at Docker API socket |
| `docker compose version` | v5.1.3, exit 0 |
| `docker compose --profile gpu config --quiet` | Exit 0 |
| `python3 scripts/docker_phase1b.py --device cpu` | Exit 1; stops at `docker version`; records `passed=false`, `gpu_verified=false` |
| `docker image inspect python:3.12.12-slim --format '{{json .RepoDigests}}'` | Exit 1: socket permission denied |
| `docker build --pull=false --platform linux/arm64 --file Dockerfile.cpu --tag tinyfault:phase1b-cpu --build-arg PYTHON_BASE=python:3.12.12-slim .` | Exit 1: socket permission denied, before any build |
| `/Users/pouyanshams/miniconda3/envs/mlenv/bin/python -m unittest discover -s tests -v` | **51 tests in 6.916 s: 48 passed, 3 skipped, 0 failures**, exit 0; existing host interpreter only |
| Same host Python, `scripts/preflight.py --device cpu` | Exit 2: PyArrow 22.0.0 absent |
| Same host Python, `scripts/verify_phase1.py --device cpu` | Exit 2: PyArrow 22.0.0 absent; no acceptance |
| AST parsing of both new Python scripts | Passed |
| `git diff --check` | Exit 0 |
| Diff of requirements, pyproject, environment, Python pin, configs, scientific contract and both source documents | Empty; exit 0 |
| Container tests, all three real Parquet tests, strict container CPU verification, new persisted Parquet interruption/resume check | **Blocked, not executed** |
| GPU image build / NVIDIA execution | **Not attempted on this Mac** |

The three skipped host tests are `test_actual_five_seed_parquet_aggregation`, `test_actual_parquet_backed_session_pause_and_resume` and `test_actual_parquet_round_trip_and_idempotent_upsert`. The host’s passing SIGTERM and exact resume tests use the existing MemoryTracker isolation path; they do not prove Parquet-backed checkpointing.

### Current blocker and next execution

The exact failure is:

```text
permission denied while trying to connect to the docker API at unix:///Users/pouyanshams/.docker/run/docker.sock
```

This task’s managed workspace grants project writes but does not permit the Docker socket connection, and its sandbox approval category is disabled. User-terminal Docker success therefore does not establish access for this task. No permissions, socket ownership, registry mirror or Docker configuration was changed, and no alternative execution route was used to bypass the restriction.

To finish CPU verification, the task needs Docker API access in its application execution permissions, or the prepared command must run in a user terminal that already has that access:

```bash
cd /Users/pouyanshams/Desktop/tinyfault
python3 scripts/docker_phase1b.py --device cpu
```

Future package-download/metadata problems must be recorded as actual errors; the earlier registry 403 remains a possible separate issue. The current build failed at socket access before registry/package operations. The recipe has not yet proved ARM64 wheel installation or Debian package connectivity.

On the intended cloud NVIDIA Linux x86_64 host only, use the README’s base pull and `python3 scripts/docker_phase1b.py --device cuda` after preparing the compatible driver, NVIDIA Container Toolkit and persistent checkout/output storage. Retain actual host/container `nvidia-smi`, image identity, environment/freeze, strict verification and persisted smoke/resume evidence. **Phase 1 acceptance stays OPEN until required cloud GPU verification is completed and reviewed**, even if CPU verification subsequently passes.

### Changed files for this continuation

Created: `.dockerignore`, `Dockerfile.cpu`, `Dockerfile.gpu`, `compose.yaml`, `scripts/docker_phase1b.py`, `scripts/docker_resume_check.py`, `docs/phase1b-command-log.txt`, `docs/phase1b-host-test-output.txt`.

Updated: `README.md`, `docs/phase1-report.md`.

Git-ignored runtime evidence: `results/docker-phase1b/host-evidence-cpu.json` and `cpu-01.log` through `cpu-04.log`. No existing experiment artifacts were overwritten. No dataset download, reference architecture, full training, quantization or fault injection was started. No Git history was modified.

## Original Phase 1 implementation evidence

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
