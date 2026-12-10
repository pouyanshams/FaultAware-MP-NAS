# Week 1 preparation and execution plan

December 10, 2026. Five of 25 production FP32 references are complete, all from M1. The supervisor has approved local CPU or MPS execution for the remaining model cohorts. Each model retains seeds 0–4 on one validated backend and runtime. M1 production artifacts, the frozen YAML configurations, the specification contract and both frozen documents passed a byte-level Git comparison against the starting commit. Bounded diagnostic runs used independent output roots.

[Phase A — Native benchmarks and approval record](phase-a-local-benchmark.md) · [Phase B — ToyCar optimization and equivalence](phase-b-toycar-performance.md) · [Phase C — Speech Commands loader and readiness](phase-c-speech-commands.md)

## Allocation and projected campaign times

| Model | Validated local choice | Estimated time per seed / five seeds | Allocation |
| --- | --- | --- | --- |
| M2 | MPS leads the synthetic probes. Official-data training and recovery still need a smoke run. | MPS ~24 min / ~2 h 01 min. CPU ~2 h 19 min / ~11 h 33 min. These estimates use fixtures and exclude validation and setup. | Validate official Speech Commands v0.02 from the existing Kaggle v2 mount and benchmark one T4. Keep M2 there if the corpus is available only in Kaggle. If the official corpus is made available locally, benchmark native MPS before placing the five seeds. |
| M3 | CPU passed the real-data equivalence and recovery checks. MPS was slower in the fixed-batch probe. | CPU ~50 min / ~4 h 11 min. | Time one T4 with the compact cache. Run M3 on Mac CPU if T4 offers little net gain or quota is tighter. |
| M4 | MPS passed a real 93-step epoch, fresh-process repeat and recovery. | MPS ~4 min 40 s / ~23 min. CPU ~10 min 20 s / ~52 min. | Run the five M4 seeds on Mac MPS. |
| M5 | MPS passed a real 154-step epoch, fresh-process repeat and recovery. | MPS ~8–11 min / ~42–55 min. CPU ~23 min / ~1 h 57 min. | Run the five M5 seeds on Mac MPS after M4. |

Start the Mac queue while Kaggle validates M2 and measures optimized M3. Use a single local workload at a time until concurrent throughput and cooling are measured. Kaggle reported about 8 h 20 min of GPU quota remaining, with refresh at 03:30 Tehran time on December 12. Current T4 comparisons and Kaggle-session checkpoint recovery for M2–M5 remain outstanding. Use independent output roots and retain the resolved configs, environment metadata, Parquet results, checkpoint hashes and interruption evidence for every model. An OS, dependency, source or device change requires a new compatible cohort or continuation on the original environment. The original held-out test sets remain reserved for the final validation-selected weights.

## Deliverable status

| ID | Status |
| --- | --- |
| D1 | Partial. Native CPU and MPS work, and real M3, M4 and M5 interruption/recovery checks passed. M2 loader fixtures passed. Official M2 execution and fresh-session Kaggle recovery for the remaining campaigns are pending. |
| D2 | Partial. Four real datasets have validated canonical manifests. The M2 loader is implemented, with official-data project manifests, per-class results and input validation pending. |
| D3 | Complete for the frozen architecture count criterion. The model definitions and expected counts are preserved. |
| D4 | Five of 25 production runs are complete. M2–M5 quality and across-seed sample standard-deviation gates are open. |
| D5 | The M1 table is available, and the remaining aggregates need the four complete five-seed Parquet cohorts. |
| D6 | The preparation reports are available. The final Week 1 report needs the remaining D1–D5 outcomes and complete GPU-hour accounting. |

## Modified files and tests

- MPS runtime and checkpoint recovery — `src/tinyfault/cli.py`, `src/tinyfault/config.py`, `src/tinyfault/training/engine.py`, `src/tinyfault/utils/precision.py`, `src/tinyfault/utils/provenance.py` and `src/tinyfault/utils/seeds.py`.
- ToyCar and shared sampler — `src/tinyfault/datasets/toycar.py` and `src/tinyfault/training/sampler.py`.
- Speech Commands integration and manifest validation — `src/tinyfault/datasets/speech_commands.py`, `src/tinyfault/datasets/__init__.py`, `src/tinyfault/datasets/common.py` and `scripts/validate_datasets.py`.
- Regressions — `tests/common.py`, `tests/test_checkpoint.py`, `tests/test_datasets.py`, `tests/test_reproducibility.py` and `tests/test_speech_commands.py`.
- Documentation — `README.md`, `docs/phase-a-local-benchmark.md`, `docs/phase-b-toycar-performance.md`, `docs/phase-c-speech-commands.md` and this file. Generated evidence and reproducing harnesses live in the local ignored `results/local-preparation-20261210/` directory.

The strict preflight and full repository suite passed **99 tests** with zero failures, errors or skips. The first targeted runs surfaced a NumPy-array assertion issue and a fixture output directory inside its protected raw root. Both were corrected and the affected tests passed in the full rerun. [Full local test log](../results/local-preparation-20261210/full-suite-final.log)
