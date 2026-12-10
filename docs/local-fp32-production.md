# Local FP32 reference campaigns

## Launch M4 from Terminal

Open a native Terminal on the MacBook Air and use the accepted, clean local Git commit with the pinned `mlenv` interpreter. Keep the laptop awake and the lid open. The foreground process belongs to Terminal and continues independently of Codex.

```zsh
cd /Users/pouyanshams/Desktop/tinyfault
PY=/Users/pouyanshams/miniconda3/envs/mlenv/bin/python
RAW=/Users/pouyanshams/Desktop/tinyfault-datasets
caffeinate -i env PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
  PYTORCH_ENABLE_MPS_FALLBACK=0 PYTORCH_MPS_FAST_MATH=0 \
  "$PY" -B scripts/local_campaign.py run --model m4 --data-root "$RAW"
```

Append `--plan` to check Git provenance, native device availability, and the complete canonical dataset manifest without creating a campaign or training. The launcher checks the raw files and reproduces the saved subject splits, all three sample lists and the training-only normalization. It pins the source commit, source digest, runtime, precision, frozen configuration and dataset fingerprints in `campaign.json`. It uses the M4 YAML to run seeds 0–4 sequentially on MPS with 100 epochs per seed, batch 64, Adam at `1e-3` with cosine decay, strict FP32 and validation macro-F1. The repository lock allows one local production launcher at a time.

The bounded sustained run measured **2.80 seconds per epoch**, or about **4 min 40 s per seed and 23 min of active epoch time** for five seeds. Plan for **about 25–35 minutes** including setup, final test passes and backup verification, subject to sustained laptop throughput. [Timing evidence](phase-a-local-benchmark.md)

## Monitor, stop, and resume

The launch terminal prints the run ID, each epoch and its validation and best F1, timed checkpoints, completion, backup verification and the aggregate gate. The production campaign root is `results/production/m4-uci-har-mps/`. It contains:

| Path within the production campaign | Contents |
| --- | --- |
| `campaign.json`, `manifests/uci_har/` | Pinned provenance, file hashes, split IDs and normalization statistics |
| `seeds/seed-N/logs/<run-id>/events.jsonl` | Per-update losses, epoch metrics, checkpoint and pause events |
| `seeds/seed-N/checkpoints/<run-id>/` | `best.pt`, `last.pt`, run configuration, environment, identity and final test ledger |
| `seeds/seed-N/results/experiments.parquet` | Authoritative per-seed experiment row |
| `results/experiments.parquet`, `results/summary.json`, `results/summary.parquet` | Consolidated completed records and the final five-seed aggregate |
| `backups/seed-N/` | Immutable archive and its verification receipt |

From a second terminal in the checkout, follow a seed after its first event appears. Replace the `0` with the active seed shown by the launcher.

```zsh
tail -f results/production/m4-uci-har-mps/seeds/seed-0/logs/*/events.jsonl
```

Press **Ctrl+C once** in the launch terminal and wait for `paused` and the command to return. The launcher saves the next safe recovery boundary and stops before the next seed. A final test evaluation already in progress can finish and be backed up. From another terminal you can send SIGTERM to the recorded Python process. Check that the PID still belongs to this launcher before sending the signal.

```zsh
campaign=results/production/m4-uci-har-mps
pid=$(cat "$campaign/campaign.pid")
ps -p "$pid" -o command=
# If this is the M4 local_campaign.py process:
kill -TERM "$pid"
```

**Resume with the exact launch command.** The launcher checks each completed seed against its checkpoint, test ledger, Parquet row, provenance, and archive hashes before skipping it. An unfinished seed resumes from its `last.pt` at the original seed output root. That checkpoint is written every 600 seconds at a completed optimizer step and at epoch and graceful pause boundaries. A hard interruption can lose work since the last durable checkpoint. Missing or conflicting recovery artifacts stop the launcher and keep the evidence available for inspection. If power or the process is lost after the test starts but before its ledger commits, the existing at-most-once policy requires reconciliation before that run can continue.

## Backup and acceptance

The launcher produces and verifies `backups/seed-N/seed.tar.gz` and `verification.json` after every completed seed, before moving on. Each archive holds the complete seed directory's tracked run evidence, its Parquet row and the campaign metadata and manifests. The receipt includes SHA-256 for the archive and each archived file. For a second copy, copy the complete `seed-N` directories to a new location on a separate disk after verification. Retain the original copies in the campaign root. To verify either copy, run this from the checkout using the interpreter above:

```zsh
"$PY" -B scripts/local_campaign.py verify-backup results/production/m4-uci-har-mps/backups/seed-0
```

The same command takes an external `seed-N` directory. After a graceful pause, a copy of the entire production campaign directory also preserves the currently active seed's latest checkpoint. For disaster recovery, verify the completed archives before extracting them into a fresh recovery directory and keep the original receipt directories under its `backups/`. The archived layout matches the campaign root. Reconstruct the verified root at the expected output path with the original checkout and runtime before using the launcher. The top-level Parquet and summary can be regenerated from verified per-seed rows.

M4 acceptance requires five complete, compatible seeds with 100 epochs and 9,300 optimizer updates per seed, the canonical HAR manifest, validation-selected best checkpoints, one committed held-out test evaluation per seed, verified backups, and a sample standard deviation of validation macro-F1 **strictly below 0.01**. The aggregate reports validation and test mean and sample SD with `ddof=1`. M4 has no external accuracy threshold. If variation exceeds the gate, keep all five seed records and report the failed gate.

## Subsequent local campaigns

Run these one at a time after the preceding local campaign finishes. Each uses its own output root, frozen recipe and dataset integrity checks.

```zsh
# M5 native MPS, after M4
caffeinate -i env PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
  PYTORCH_ENABLE_MPS_FALLBACK=0 PYTORCH_MPS_FAST_MATH=0 \
  "$PY" -B scripts/local_campaign.py run --model m5 --data-root "$RAW"

# M3 native CPU, after M5 if assigned locally
caffeinate -i env PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
  "$PY" -B scripts/local_campaign.py run --model m3 --data-root "$RAW"
```

M5 writes to `results/production/m5-mitbih-mps/`. It needs the original verified MIT-BIH records and the same pinned WFDB/SciPy environment. Its bounded real-data projection is **42–55 minutes for five seeds**, plus setup and exports. M3 writes to `results/production/m3-toycar-cpu/`. It needs the verified ToyCar WAVs and original archive for canonical CRC verification. It shares the optimized, versioned clip-frame cache under `results/production/feature-cache/` across seed processes and restarts. Allow about **4 h 11 min** of active epoch time for five CPU seeds, plus cache warm-up, validation setup and exports. [M5 timing](phase-a-local-benchmark.md) · [M3 timing and cache](phase-b-toycar-performance.md)

M2 uses the separate [Kaggle validation and T4 benchmark workflow](m2-kaggle-workflow.md).
