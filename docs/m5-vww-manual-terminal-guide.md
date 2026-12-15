# TinyFault M5 VWW Terminal handover

The authorized cohort is **seeds 0, 1, and 2**, each at 50 epochs, sequentially on the Apple M4 CPU. These runs use TinyFault’s custom image-level split, pinned MLCommons model and recipe. The split holds out 10,861 test images and excludes the 1,000 indexed vww01 images from all partitions. The test gate is three final verified checkpoints.

## 1. Prevent the original supervisor from starting another run

The inspected supervisor, PID **29848**, executes `range(5)`. As soon as seed 0 exits successfully, it verifies the receipt and starts seeds 1, 2, 3 and 4 sequentially. At the end it calls its five-seed evaluator and reporter. Editing the source file on disk will leave the already-loaded loop in memory. The seed 0 training process is PID **29850**, a separate child. PID **29849** is its supervisor’s caffeinate assertion, and PID **29872** is the trainer’s resource tracker. **Leave the unrelated D6 processes 30438 and 30439 alone.**

In Terminal, check the exact process identities first. The guarded block suspends only PID 29848, preserving both the trainer and the caffeinate assertion while seed 0 finishes. A positive PID targets one process. If the check refuses or the identities changed, inspect the new process tree before doing anything further.

```zsh
ps -ww -p 29848,29849,29850,29872,30438,30439 -o pid,ppid,stat,etime,%cpu,rss,command
if ps -ww -p 29848 -o command= | rg -q 'run_custom_campaign\.py' &&
   ps -p 29850 -o ppid= | awk '$1 == 29848 { found = 1 } END { exit !found }' &&
   ps -ww -p 29850 -o command= | rg -q 'production_train\.py 0 '; then
  kill -STOP 29848
  ps -ww -p 29848,29849,29850,29872 -o pid,ppid,stat,etime,%cpu,rss,command
else
  printf '%s\n' 'Process identities changed. Inspect the process tree before sending a signal.' >&2
fi
```

PID 29848 should show `T` in the status column. PID 29850 should remain running or sleep normally between updates. Confirm that its batch or epoch counters continue to advance. Leave PID 29848 suspended. Resuming it would reactivate its original five-seed loop. The stopped supervisor still holds the VWW campaign lock.

## 2. Open the venv and monitor seed 0

```zsh
cd "$HOME/Desktop/tinyfault"
export VWW="$PWD/results/m5-vww-mlperf"
source "$VWW/.venv/bin/activate"
python -V
tail -n 10 "$VWW/production-cpu/seed-0.log"
tail -n 3 "$VWW/checkpoints/custom-seed-0/epochs.jsonl"
tail -f "$VWW/production-cpu/seed-0.log"
```

Use Control-C to leave `tail -f` in the monitoring terminal. The training job runs separately. For process, CPU and memory checks, run these from another Terminal tab. `rss` is in KiB. macOS reports CPU use across cores, so values can exceed 100%.

```zsh
ps -ww -p 29848,29849,29850,29872 -o pid,ppid,stat,etime,%cpu,rss,command
ps -ax -o pid,ppid,stat,etime,%cpu,rss,command | rg '[p]roduction_train\.py|[m]anual_three_seed\.py|[r]un_custom_campaign\.py'
pmset -g batt
df -h "$VWW"
```

The active seed 0 launch receipt records 20 epochs at 0.001, 10 at 0.0005 and 20 at 0.00025, each with a fresh Adam optimizer. The pinned trainer uses batch size 32, categorical cross-entropy, FP32 CPU execution, the frozen train and validation directories, and a final-epoch HDF5 save. It has 2,716 optimizer updates per epoch. Validation uses the upstream generator settings and is for reporting only.

Every fifth epoch the adapter saves an HDF5 snapshot and digest receipt in `checkpoints/custom-seed-0/progress/`. Each snapshot includes model weights and that stage’s Adam state. Each epoch also receives a row in `epochs.jsonl`. Final completion is gated on `receipt.json`, the upstream checkpoint at `trained_models/vww_96.h5`, and independent checks of the checkpoint, optimizer state, epoch records and hashes. The stage-3 Adam counter should be 54,320 at completion, representing the last 20 epochs. The total across stages is 135,800.

## 3. Verify seed 0, then retire only the stopped supervisor

Wait for the seed 0 training process to finish. With its parent suspended it may appear as `Z` until the parent is removed. A running or sleeping seed 0 process means it is still active. The verifier is read-only and requires all 50 epochs, the complete stdout/stderr epoch records, a matching SHA-256, finite checkpoint and optimizer values, and a match between the final and epoch-50 progress weights.

```zsh
ps -ww -p 29848,29850,29872 -o pid,ppid,stat,etime,command
python -B "$VWW/manual_three_seed.py" verify 0
shasum -a 256 "$VWW/checkpoints/custom-seed-0/trained_models/vww_96.h5"
```

Only after verification succeeds and the seed 0 worker has exited or is a zombie, retire the still-suspended supervisor. This guarded command refuses to act on a running trainer or on a reused PID. The verifier runs again inside the guard. Killing the stopped parent with SIGKILL avoids resuming its Python loop. No process group is signaled.

```zsh
if python -B "$VWW/manual_three_seed.py" verify 0 &&
   ps -ww -p 29848 -o command= | rg -q 'run_custom_campaign\.py' &&
   ps -p 29848 -o stat= | rg -q '^[[:space:]]*T' &&
   ! ps -p 29850 -o stat= | rg -q '^[[:space:]]*[^Z[:space:]]'; then
  kill -KILL 29848
else
  printf '%s\n' 'Supervisor left untouched. Recheck the process states and seed-0 receipt.' >&2
fi
ps -ww -p 29848,29849,29850,29872,30438,30439 -o pid,ppid,stat,etime,command
```

## 4. Train seeds 1 and 2 one at a time

The manual command acquires the original VWW campaign lock, verifies each earlier seed, checks the frozen split and invokes the unchanged `production_train.py` with a fresh model and an exclusive output directory. It saves logs and holds a caffeinate assertion while the child runs. Leave the training tab open and use another tab for `tail -f`. Do each block in order.

### Seed 1

```zsh
python -Bu "$VWW/manual_three_seed.py" train 1
```

Monitor in a separate tab and verify after the training command exits.

```zsh
cd "$HOME/Desktop/tinyfault"
export VWW="$PWD/results/m5-vww-mlperf"
source "$VWW/.venv/bin/activate"
tail -n 10 "$VWW/production-cpu/seed-1-manual.log"
python -B "$VWW/manual_three_seed.py" verify 1
shasum -a 256 "$VWW/checkpoints/custom-seed-1/trained_models/vww_96.h5"
```

### Seed 2

```zsh
python -Bu "$VWW/manual_three_seed.py" train 2
```

```zsh
tail -n 10 "$VWW/production-cpu/seed-2-manual.log"
python -B "$VWW/manual_three_seed.py" verify 2
shasum -a 256 "$VWW/checkpoints/custom-seed-2/trained_models/vww_96.h5"
```

### Interrupted training

The saved HDF5 keeps model and optimizer state but the trainer does not persist complete RNG, directory-iterator, and fit/phase state. It has no exact mid-run resume procedure. Passing a progress checkpoint to upstream `train_vww.py` loads it and then runs all three stages from their start, including recompiling Adam. That does not reproduce the original run. Preserve the interrupted directory, logs and SHA-256 receipts and diagnose the failure. A replacement must start from a fresh initialization with the same seed in an exclusive attempt directory. The supplied manual command refuses to overwrite an existing run or log. Seed 0’s active attempt should be allowed to finish.

## 5. Final held-out evaluation

Use the manual three-seed command once all three verifiers succeed. The original automated evaluator and reporter are hardcoded for five seeds. The manual command freezes checkpoints 0–2, verifies the CPU exports on validation examples, and evaluates each final checkpoint on the untouched test partition once. If a once-only attempt was started and has no metrics receipt, the command refuses to score it again and preserves the partial evidence for review.

```zsh
python -B "$VWW/manual_three_seed.py" verify 0 &&
python -B "$VWW/manual_three_seed.py" verify 1 &&
python -B "$VWW/manual_three_seed.py" verify 2 &&
env TF_USE_LEGACY_KERAS=1 CUDA_VISIBLE_DEVICES=-1 TF_CPP_MIN_LOG_LEVEL=2 PYTHONHASHSEED=0 \
  /usr/bin/caffeinate -i "$VWW/.venv/bin/python" -Bu "$VWW/manual_three_seed.py" evaluate
```

After completion, read the manual cohort summary and independently check the final manifest from the repository root.

```zsh
cd "$HOME/Desktop/tinyfault"
cat results/m5-vww-mlperf/confusion_matrices/manual-cohort-012/per_seed_metrics.csv
cat results/m5-vww-mlperf/confusion_matrices/manual-cohort-012/summary.json
shasum -a 256 -c results/m5-vww-mlperf/confusion_matrices/manual-cohort-012/SHA256SUMS.txt
```

The manual cohort directory holds the frozen checkpoint identities, per-seed prediction files, confusion matrices, class precision, recall and F1, mean and sample SD Top-1, and artifact digests. The main five-seed campaign logs and historical benchmark evidence remain available separately. The custom split’s 80% and 85% targets are internal TinyFault targets.

[Frozen split audit](../results/m5-vww-mlperf/splits/split_audit.json) · [Seed 0 launch receipt](../results/m5-vww-mlperf/checkpoints/custom-seed-0/launch.json) · [Running log](../results/m5-vww-mlperf/production-cpu/seed-0.log) · [Manual entry point](../results/m5-vww-mlperf/manual_three_seed.py)
