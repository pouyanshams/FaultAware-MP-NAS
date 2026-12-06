# M1 release integration audit

The pre-integration checkout and GitHub `main` both pointed to `e6b22257727292d780873181af4ab0e293638d4c`. The dedicated M1 notebook was the sole untracked file, with no tracked changes or staged additions. The local backup branch `backup/pre-m1-cleanup-20261206` points to that commit. The notebook was separately checksummed and copied into the pre-change snapshot because branches capture committed files.

| Area reviewed | Disposition |
|---|---|
| Frozen Phase 0 documents, Week 1 plan, scientific contract, configs, requirements | Keep byte-for-byte. These define the experimental contract. |
| Dataset and model implementations, manifests, training, evaluation, scripts, tests, Docker CPU/GPU | Keep. Four real loaders and all five reference architectures remain covered by the existing checks. Speech Commands V2 real-data loading is still open. |
| Kaggle notebooks, migration reports, source and checkpoint evidence | Keep the dedicated M1 notebook as the current campaign entry point and retain the existing five-model and bounded verification notebooks for their documented purposes. The export records the source revision and source bundle used in training. |
| `scripts/colab_preflight.py`, `scripts/package_colab.py`, `colab/` | Keep. Kaggle preflight and packaging import the shared helpers, source packaging includes the Colab notebook, and the native suite checks the helpers and notebook. |
| `docs/colab-preflight.md`, `docs/colab-phase4.md` | Keep as workflow history. Phase 4 links to the transfer instructions and records the incomplete first package attempt. The current entry point is the dedicated Kaggle M1 notebook. |
| Root `phase1-report.md` | Keep. It is a historical snapshot with a fingerprint and retention decision recorded in the authoritative [Phase 1 report](phase1-report.md) and [Phase 1B acceptance evidence](phase1b-cpu-acceptance.json). Its current bytes differ from the canonical report. |
| Ignored historical results and incomplete preparation artifacts | Keep existing local evidence. Phase 1B, Phases 2–4, and the Kaggle migration cite these artifacts. Full logs and checkpoint binaries stay outside ordinary Git history. The approved earlier cleanup already removed the byte-identical notebook copy, redundant manifest copies, generated metadata, caches, and inactive local environments. |
| Root README status and CLI descriptions | Update Phase 1–4 status, current real-loader availability, and the completed Kaggle M1 campaign. Preserve the historical reports and experimental configuration. |

This integration removes no existing files. The new [M1 result bundle](../results/M1-CIFAR10/README.md) versions the authoritative aggregate, per-seed Parquet table, verified report, frozen campaign configuration, and provenance. The original archive contains the complete campaign, including checkpoints, logs, and the per-file SHA-256 index.
