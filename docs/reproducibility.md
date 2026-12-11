# Week 1 reproducibility

The production Parquet rows contain the resolved configurations, environment identities, Git SHAs, split fingerprints, preprocessing fingerprints, selected epochs, test metrics and recorded durations. The checkpoint inventory records the best and latest checkpoint hashes for each run, the test ledger hash and its backup location or receipt. [Per-seed provenance](../results/week1/campaign-audit.json) · [Dataset checksums and split fingerprints](../manifests/week1/verification.json)

## Runtime and source

| Model | Recorded backend | Python | PyTorch | CUDA build |
| --- | --- | --- | --- | --- |
| M1 | Kaggle Tesla T4 | 3.13.16 | 2.11.0+cu130 | 13.0 |
| M2 | Kaggle Tesla T4 | 3.12.12 | 2.10.0+cu126 | 12.6 |
| M3 | Apple M4 CPU | 3.12.12 | 2.10.0 | — |
| M4 | Apple M4 MPS | 3.12.12 | 2.10.0 | — |
| M5 | Apple M4 MPS | 3.12.12 | 2.10.0 | — |

M1 records base commit `81a25f5ca2a9f07e2e7089a3ea9ba7d1c3abe393` and `git_dirty=true`. Its archived source manifest and source digest identify the exact training snapshot. M2–M5 record clean commit `1ce9d08f90b585ea02f7d15c77027cb423ce48f6`. Each five-seed cohort used one environment identity. Full resolved configs are embedded in the original Parquet rows. [M1 source manifest](../results/M1-CIFAR10/provenance/source-manifest.json) · [M2 campaign config](../results/week1/m2/campaign.json) · [M2 Linux dependency lock](../results/week1/m2/resolved-linux-cu126.txt) · [Model YAMLs](../configs/)

## Checkpoints and recovery

| Model | Recorded recovery observations |
| --- | --- |
| M1 | Production seed 0 records a pause and resume. The bounded CUDA replay matched the loss trace and model, optimizer, scheduler, sampler and global RNG states. The private DataLoader RNG differed by one iterator draw. |
| M2 | A validation-only diagnostic saved at update 15 and resumed in a fresh process in the same Kaggle session. The process restored the model, optimizer, scheduler, sampler, training step, global RNGs and DataLoader RNG, then stopped at update 30. The production archive was separately restored into a fresh directory. |
| M3 | The six-update real-data diagnostic compared uninterrupted execution with continuation from update 3. Loss and checkpoint states matched. The feature cache preserved sample order and the log-mel window tensors. |
| M4 | Real-data repeat and recovery runs recorded matching loss traces, metrics, model, optimizer, scheduler, sampler and RNG states on MPS. |
| M5 | Real-data repeat and recovery runs recorded matching loss traces, metrics, model, optimizer, scheduler, sampler and RNG states on MPS. |

The production artifact review read the best and latest checkpoints and the completed test ledger for each of the 25 seeds. It matched the selected epochs and test metrics to the saved records without scoring the held-out datasets again. [Recovery measurements and source hashes](../results/week1/reproducibility-evidence.json)

## Archives and regeneration

| Model | Archive | Indexed files | Archive bytes | Archive SHA-256 |
| --- | --- | ---: | ---: | --- |
| M1 | [GitHub release](https://github.com/pouyanshams/FaultAware-MP-NAS/releases/tag/m1-cifar10-v1.0.0) | 82 | 15,621,583 | `91bcc7a5fd98e329d737638080f862f5eb2f35901022fee8e91418f0164eb8fa` |
| M2 | [Private Kaggle output, version 2](https://www.kaggle.com/code/pouyanshaams/tinyfault-m2-fp32-production-20261211/output?scriptVersionId=380995308) | 64 | 45,600,192 | `4fe54f98d20a91be3b204d96d06f8cf6799f310c95c7b1f303a109a96d918d0a` |

The original M2 archive, its embedded index and its source receipt are retained with the production output. The publication includes the exact file index and a checksum receipt view with the archive digest, size, file count, and SHA-256 of the source receipt. Independent seed backups for M2–M5 are recorded in the per-seed inventory. M3–M5 backups are stored with the original local campaign directories. [M2 file index](../results/week1/m2/archive-files.json) · [M2 checksum receipt](../results/week1/m2/export-verification.json) · [Backup hashes](../results/week1/campaign-audit.json)

Run these commands from the repository root with the pinned analysis environment. For machine-readable regeneration, pass `--format json` or `--format parquet --output <path>` to the results script.

```bash
shasum -a 256 -c results/week1/SHA256SUMS.txt
python scripts/week1_datasets.py
python scripts/week1_results.py
python scripts/week1_results.py --table seeds
```
