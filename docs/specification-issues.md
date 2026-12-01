# Specification issues and explicit infrastructure decisions

The two unchanged source documents are `week1-plan.md` and `phase0-spec-v1.md` in this directory. Phase 0 provides the agreed detailed interpretations and leakage correction. Their SHA-256 digests and the resolved scientific configuration digests are recorded in `src/tinyfault/spec_contract.json`. The contract is an accidental-change guard, not a tamper-proof signature; a future scientific revision must be documented and reviewed before updating it.

No architecture, dataset preprocessing or training recipe was intentionally changed during Phase 1. Configs describe the future implementations; they are not implementations of the five networks or loaders. In particular M1 remains width 16; the M2 frame-first MFCC frontend and GAP remain explicit; M3 has one shared AE; M5 excludes record 201 from development and preserves DS2.

## Explicit three-seed exception

The user's Phase 1 request authorizes an optional three-seed protocol. Defaults remain five seeds 0–4. `--seed-protocol three` selects exactly 0–2 without changing split seed 20261121 or the architecture/recipe. It is recorded as a separate protocol and never pooled with five-seed results. It does not satisfy the original 25-run deliverable and does not retrospectively make a five-seed cohort complete.

## Deferred scientific details

- Real split manifests, data hashes, class counts and feasibility of the M5 four-record validation selection require actual data in Phase 2.
- Phase 0 describes Speech Commands silence offsets as hash-derived but does not specify the complete synthetic-ID naming and digest-to-offset mapping. Phase 2 must explicitly document that convention before generating fixed evaluation examples. No silence generation is implemented here.
- Version-specific numerical equivalence of the MFCC/log-mel/filter routines must be tested with actual frontend implementations in Phase 2; installing a library does not establish equivalence.
- All architecture count/folding checks need actual modules in Phase 3. Config count assertions are not measurements of implemented reference networks.
- M3's AUC target 0.85 remains a project quality gate, not a promised result or proof of official benchmark equivalence.

## Infrastructure restrictions and open verification

- The pinned runtime targets Python 3.12.12, Torch 2.10.0, NumPy 2.3.4, PyYAML 6.0.3, PyArrow 22.0.0 and FileLock 3.21.2. These are software choices, not changes to the scientific protocol.
- Exact mid-epoch resume currently requires `num_workers=0`. Stateful augmentation is restored through Python/NumPy/Torch RNG state, and sampler position is committed after the optimizer step. Prefetching workers are rejected, rather than claimed reproducible.
- The ten-minute timer is checked after completed optimizer steps. A checkpoint can be delayed by one long step; it never serializes a partially updated optimizer. SIGINT/SIGTERM request a stop at the same safe boundary. SIGKILL/power loss resumes the last successful atomic checkpoint.
- The strict resume identity requires matching config, seed protocol, split/preprocessing fingerprints, code/source identity, device, and environment. Cross-device or changed-environment continuation is intentionally rejected; it is not an exact resume.
- Test evaluation uses an at-most-once ledger under the session lock. A crash after evaluation starts and before its result is committed is ambiguous; resume stops for explicit reconciliation instead of quietly rerunning test.
- On an uncommitted export, `git_sha` is null, never invented. A source digest still identifies the actual implementation. In a committed checkout the actual HEAD hash is stored. The delivered export records its build commit in `SOURCE_COMMIT`.
- Direct dependencies and platform-independent Torch dependencies are pinned. The CUDA wheel selects its exact vendor runtime requirements; archive wheels and save `pip freeze --all` for durable platform-specific reproduction. A clean installation and cloud CUDA execution still need verification on a network-enabled host.
- No PyArrow wheel is available in this task's test environment, and package installation failed at DNS resolution. Real Parquet round-trip tests are present but were skipped. CPU engine tests use an explicitly named in-memory test double, not a production tracking fallback.
- CUDA is unavailable in the tested environment. No claim is made about GPU execution, cloud session persistence, GPU training speed or completed cloud resume verification.

Phase 1 must remain open until the strict verification and synthetic Parquet-backed interruption/resume exercise pass on the intended cloud GPU. No full model training is needed to close those infrastructure checks.
