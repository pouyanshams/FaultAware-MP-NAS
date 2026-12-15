# M2 Q2 seed 4 recovery plan

14 December 2026 · CPU-only review · Production authorization required

**Recommend continuing from step 16 in a new private workspace, with the original selected WAVs copied and hash-checked on local scratch first.** Plan for 30 minutes at minimum under those conditions. Request a 45-minute execution ceiling, including the scratch copy and cleanup, plus environment setup and artifact transfer. No further session has been authorized or started.

The [original Kaggle run](https://www.kaggle.com/code/pouyanshaams/tinyfault-m2-q2-seed-4-20261214-qycdok) ended after 2,699.013 seconds. It recorded 370 updates, saved **16**, and completed **zero** epoch validations. The remaining work is **3,684 updates**, including a replay of steps 17–370. There is no best checkpoint, validation score, D2 decision, test ledger or completed production receipt. Keep D5 at 39/50 and M2 at 9/10.

## 1. What can be recovered

Run `M2-s4-81c3fc9d90ac` used the archived Week 2 production source. The current checkout differs in the CLI, QAT model and engine. This review used the [original package](../results/week2-qat-production-20261211/provenance/m2-d5-source.zip) with every member verified. [Full field inventory](../results/week2-m2-q2-s4-cpu-review.Y2Dcjx/checkpoint-audit.json) contains all 12 payload fields, nested values, tensor shapes, types, ranges and byte digests. The [Mac evidence archive](../results/week2-m2-q2-s4-20261214.QyCdOK/authorized/mac-seed4-evidence.tar.gz) and [original partial receipt](../results/week2-m2-q2-s4-20261214.QyCdOK/authorized/seed4-partial-receipt.json) remain intact.

| Evidence | CPU finding |
|---|---|
| [Retained last.pt](../results/week2-m2-q2-s4-20261214.QyCdOK/authorized/mac/tinyfault-d5-m2-seed4-v1/production/M2/Q2/seed-4/checkpoints/M2-s4-81c3fc9d90ac/last.pt) | 346,047 bytes. SHA-256 `ac8bba0f5430bbfb374ec4506237800ef0f9f008e50c62299f0734a85e3c4c5d`. Matches the worker manifest and the independently reread archive. |
| Schema, identity, configuration | Version 1, same run ID, recorded Git revision and dirty flag, source, environment, seed 4, five-seed protocol, FP32 initializer, split, preprocessing, test split, device and integer evaluator. Exact resolved configuration equals the published recipe, JSON and Parquet metadata. |
| Progress | Epoch index 0, global step 16, `running`, 7.260574 accumulated trainer seconds at save. No best epoch, best score or test metric. The earlier running Parquet row recorded 6.830604 seconds before serialization. The [terminal receipt](../results/week2-m2-q2-s4-20261214.QyCdOK/authorized/mac/tinyfault-d5-m2-seed4-v1/terminal.json) supersedes both for process status. |
| Model | Strict load and equality on all 102 entries. All numeric tensors finite. Ten FP32 affine weights changed from the folded seed-4 initializer. Largest absolute changes per layer range from 0.001308 to 0.001538. All ten frozen biases, clipping scales and grid indices match the initializer. Clipping epoch 0. |
| Quantization | W4/A8, no overrides. Twelve observers each report 16 updates. Recomputed scales and zero points agree with stored extrema. Version and site maps agree. |
| Adam and scheduler | Twenty parameter slots. Only the ten trainable weights have Adam state. Each counter is 16. Both moment arrays per weight have the expected shapes and types, finite values, and nonnegative second moments. Exact round-trip of groups and buffers. Constant LambdaLR, 0.0001, last epoch 0, initialization count 1. No epoch scheduler advance. |
| Precision | Strict FP32, deterministic algorithms, TF32 and autocast disabled. No AMP scaler is required or stored. |
| Sampler and loader | 36,923 samples, batch 100, seed 4, epoch 0, cursor 16. Complete permutation verified. The suffix starts with batch 17 after 1,600 consumed examples. This epoch has 354 batches left, including the final 23 examples. Private loader RNG matches a single iterator seed draw and is preserved on iterator recreation with zero workers. |
| Python, NumPy and torch CPU RNG | Python and NumPy MT19937 states restore exactly and match seed 4. Rebuilding the initial model and replaying only the augmentation RNG calls reconstructed the saved torch CPU state byte-for-byte. The recorded silence IDs, files, offsets and gains matched 130/130 through step 16 and 2,947/2,947 afterward. No audio, gradient, optimizer update or held-out inference was used. |
| CUDA RNG | One 16-byte uint8 state, little-endian words 4 and 640. The frozen restore routine correctly refused a CPU-only topology. A matching CUDA generator and dropout sequence cannot be verified on this Mac. |

### Why the hashes differ and why 354 updates are missing

The [recovery receipt](../results/week2-m2-q2-s4-20261214.QyCdOK/authorized/mac/tinyfault-d5-m2-seed4-v1/production/M2/Q2/seed-4/recovery.json) records the pause after step 16 with digest `8260826bc616e35ba3dc578be8c4fd558daa4eb0f2272c514ccbd7a915478fba`. The next child resumed, set status to `running`, updated elapsed time and saved again **before** its first new batch. This explains the different final digest. The earlier paused bytes are unavailable for a direct comparison. Preserve that historical receipt and bind the new attempt to the retained digest separately.

The [frozen engine](../results/week2-m2-q2-s4-cpu-review.Y2Dcjx/frozen/src/tinyfault/training/engine.py) commits the sampler after Adam and then logs each step. [Checkpoint serialization](../results/week2-m2-q2-s4-cpu-review.Y2Dcjx/frozen/src/tinyfault/training/checkpoint.py) deep-copies state and uses a same-directory temporary file, file fsync, atomic replace and, for integer QAT, directory fsync. All 140 ZIP members passed CRC checks, the end record was intact, and all 33 Mac archive members matched their source files. This is strong evidence for an intact, coherent save. It cannot prove the filesystem's behavior under every possible crash.

The 600-second timer starts in the trainer after the training dataset is built. Only 83.53 seconds separated the final resume event and step 370. The timer never fired and epoch-end saving follows validation. The supervisor signaled the process group during the gap after the last batch. No subsequent pause, best selection or epoch commit is recorded. A log entry contains neither model updates nor Adam moments. Never advance the cursor using the log.

**Scientific decision.** A continuation is valid from the saved boundary with the same frozen stack and verified inputs. Bitwise CUDA equivalence remains conditional. During a future authorized continuation compare every replayed loss and available silence record at steps 17–370 with the archived log, ignoring wall timestamps. Stop on the first discrepancy and retain both attempts. Even a match cannot establish equality to unsaved step-370 weights.

## 2. Where the time went

[All 108 samples](../results/week2-m2-q2-s4-cpu-review.Y2Dcjx/monitor-108.csv) matched the [Kaggle console](../results/week2-m2-q2-s4-20261214.QyCdOK/authorized/mac/kaggle-execution.log). [Computed intervals and cohort comparisons](../results/week2-m2-q2-s4-cpu-review.Y2Dcjx/timeline.json) use the [event log](../results/week2-m2-q2-s4-20261214.QyCdOK/authorized/mac/tinyfault-d5-m2-seed4-v1/production/M2/Q2/seed-4/logs/M2-s4-81c3fc9d90ac/events.jsonl), launcher clock and supervisor receipts. The execution window was 00:27:00.732–01:11:59.747 Tehran time on 14 December. The brief browser outage did not interrupt worker logging.

**Outside the execution budget.** The notebook recorded 72.262 seconds of setup. Console markers place GPU inventory, mount and archive checks at about 3.17 s, Python and venv setup at 1.54 s, dependency installation at 53.02 s, pip checks and freeze at 0.05 s, and the combined runtime gate plus final checks at 14.46 s. These are intervals between console messages, including adjacent work. The platform clock also includes about 9.3 s before the first preflight message and output conversion afterward. Total quota charged was 2,788.425 s, consistent with one session-time charge on the two-T4 host.

| Elapsed seconds | Duration | Observed boundary |
|---|---:|---|
| 0–2,245.102 | 2,245.102 s | Guarded launcher through trainer `started`. No internal phase markers. |
| 2,245.102–2,247.381 | 2.279 s | Initial tracking, save, first batch and first logged update. |
| 2,247.381–2,250.807 | 3.426 s | Steps 2–15 and first pause. |
| 2,250.807–2,281.104 | 30.296 s | Process transition, reload and first resume. |
| 2,281.104–2,282.298 | 1.194 s | Step 16 and second pause. |
| 2,282.298–2,312.565 | 30.267 s | Recovery verification, process transition and second resume. |
| 2,312.565–2,313.717 | 1.152 s | Restart save and step 17. |
| 2,313.717–2,396.095 | 82.378 s | Steps 18–370. Last loss 0.197482, mean across 370 finite losses 0.301114. |
| 2,396.095–≈2,685.002 | ≈288.907 s | After last batch, before any completed validation. Clipping refresh, CPU snapshot and validation input/scoring are possible. No finer progress marker. |
| ≈2,685.002–2,699.013 | ≈14.011 s | Watchdog termination and grace period. Campaign exit −15, timeout true. Signal timing uses console offsets. |

Sample numbers are one-based. Samples 1–90 showed step 0, no checkpoint and 0% utilization (0 MiB twice, then 3 MiB). Samples 91–93 showed steps 15, 15, 16 and a 346,047-byte file. Samples 94–96 showed steps 83, 190, 297 at 11%, 10%, 11% and 381 MiB. Samples 97–108 showed step 370 at 0% and 393 MiB. Sample 94 read events just before step 84 and stamped UTC after querying the GPU. Its recorded loss matches step 83. Every validation list was empty. These snapshots cannot measure integrated GPU busy time. Campaign stdout, stderr and the last process log were empty. The two pause logs agree with the events.

### Attribution and uncertainty

The dominant explanation is **serial first access to thousands of WAVs on the mounted dataset**. The elapsed time can be localized to pre-trainer work. The original logs cannot establish the exact seconds spent inside each operation.

* The launcher checks the manifest lazily. In the first child, [reference component construction](../results/week2-m2-q2-s4-cpu-review.Y2Dcjx/frozen/src/tinyfault/training/reference.py) builds the model and requests `bundle.train`. The [speech loader](../results/week2-m2-q2-s4-cpu-review.Y2Dcjx/frozen/src/tinyfault/datasets/frozen.py) reads and hashes 33,846 distinct speech files and four noise files serially. It decodes the four noise files. This precedes initializer loading, QAT folding and clipping, model transfer, optimizer construction and the trainer's first event. A CPU counting probe observed exactly 33,850 hash requests, zero before split access and zero additional requests on repeated access in the same process.
* MFCC setup builds a window and filter bank. The [dataset](../results/week2-m2-q2-s4-cpu-review.Y2Dcjx/frozen/src/tinyfault/datasets/speech_commands.py) generates augmented waveforms and MFCCs per example during iteration. There is no up-front computation of 36,923 feature tensors. The first 2.279-second update interval includes the first batch. No separate WAV, MFCC, import, CUDA initialization or model timing exists on this worker. The 3 MiB readings do not time CUDA initialization.
* The two subsequent process transitions each took about 30 s. Subtracting their mean from 2,245.102 s gives **about 2,215 s of excess startup**, or roughly 65 ms per cold training file if wholly attributed to file access. This proxy includes launcher-only checks, imports and initial folding. The [previous cohort](../results/week2-d2-recovery-20261212-v1.GrMfKc/finalize-20261212.YzkT4C/m2-complete-remote-output/execution.log) independently shows a 2,184 s excess outside the trainer events for its first run versus the Q2 median. Its first validation gap was 308 s versus 51 s warm. This is consistent with the final 289 s gap here.
* [Three separate Mac CPU probes](../results/week2-m2-q2-s4-cpu-review.Y2Dcjx/cpu-probes.jsonl) used a recording substitute for file I/O. Imports and precision setup took 2.37–2.74 s, config and manifest 0.167–0.173 s, MFCC constructor and lookup 8.81 s initially then 0.59–0.60 s, simulated train enumeration 0.87–0.91 s, reference model 0.005–0.006 s, and initializer verification, folding and clipping 0.073–0.074 s. These numbers characterize the Mac only. They are excluded from Kaggle estimates.
## 3. Execution design for a future approval

### Budget and options

Step 17 to step 370 spans 353 intervals in 82.378 s, or **4.285 updates/s**. From the saved boundary, 354 + 9 × 370 = 3,684 updates take about 860 s at this rate. This excludes validation and finalization. Four previous warm Q2 campaigns lasted 1,406–1,435 s end to end. Their median from the second resume to trainer completion was 1,278 s.

| Estimate with a verified local copy | Seconds | Basis |
|---|---:|---|
| Input copy | 74 | [Prior Kaggle log](../results/m2-kaggle-preparation-20261210/environment-repair-20261211/production-v2/production.log), 73.6 s for speech alone. Allow extra for noise, lists and checks. |
| Remaining updates | 860 | Seed-4 rate applied to every remaining batch |
| Ten validation gaps | 478 | Q2 median sum from last batch to epoch event, including clipping and saves |
| Final trainer work | 56 | Median from epoch 10 to completion, including the once-only test |
| Startup and campaign tail | 89 | Median warm wall time outside trainer events, including independent D2 and backup |
| **Projected total** | **1,557** | **About 26 min**, rounded components. No new GPU timing was obtained. |

**30 min is the practical lower planning bound with local inputs**, leaving about four minutes over this projection. Request 45 min to cover variability. The proposed allocation allows up to 5 min for verified scratch preparation, 35 min for the campaign child budget and 5 min for shutdown and finalization. Enforce the total separately. The existing campaign timer alone does not bound its final evaluation and export. Budget about 50 min of available Kaggle quota with setup and notebook shutdown. Check actual quota, competing jobs and accounting before a new launch.

* **Resume** keeps the original run ID and the 15→16 recovery proof. It saves only about four seconds of optimizer work, plus approximately a minute of process transitions. Its main advantage is continuity and a direct replay check against existing evidence.
* **Fresh seed 4** would start from the same FP32 initializer under a new run ID, repeat the two pauses and all 3,700 updates, and require separate authorization. Expect roughly 26–27 min with local inputs. Never pool both attempts or choose one by performance. If the resume gates fail, stop for review.
* **Direct cold mount** risks another timeout for either option. Adding the first cohort's excess pre/post work, first validation and finalization (2,184 + 257 + 283 s) to 1,424 s warm gives about 69 min. Without verified local inputs, plan for at least 75 min and obtain a new decision. Do not silently extend the limit.

### Preparation and safeguards

1. Reuse the [pinned image and inputs](../results/week2-m2-q2-s4-20261214.QyCdOK/authorized/submission-request.json), original source package, launcher checks, published manifest and dependency lock. Require Python 3.12.12, PyTorch 2.10.0+cu126, CUDA 12.6, the matching driver and environment ID, exactly one worker-visible Tesla T4, no distributed ranks, and the original deterministic FP32 policy. Keep W4/A8, Adam at 0.0001 constant, 10 epochs, batch 100 and zero loader workers.
2. In an exclusive scratch directory outside the source and output trees, use 32 bounded **I/O threads only** following the [prior copy routine](../results/m2-kaggle-preparation-20261210/environment-repair-20261211/run-m2-production.py). Copy the raw bytes of exactly the 42,410 hash-bearing manifest paths, preserving relative names. These comprise 33,846 training, 4,074 validation and 4,482 test speech WAVs, six background files and both official lists. Verify source and local SHA-256 against the published inventory, reject missing, extra or unsafe paths, and freeze the copy. Speech alone is 1,334,250,274 bytes. Reserve at least 3 GiB scratch and 1 GiB output space, plus the original environment footprint. Never export raw audio. No feature cache, extra test evaluation, reordered training, skipped hashes or modified loader. The existing speech loader ignores the processed-cache argument.
3. Attach version 1 outputs read-only. Verify the original manifest digest `72e8f83c268d5b4eb417ab4a7069abe6c8a821085eca47c98fdaa2316ea71cf8` and every listed member. Confirm no later checkpoint, result or test ledger exists elsewhere. Require the original `recovery.json`, initializer, model, identity and configuration checks. Keep the original and Mac archive immutable. Use a fresh continuation directory, never the old launcher’s fixed destination.
4. Record monotonic timestamps around imports, manifest checks, every 5,000 copies, model construction, CUDA readiness, first batch, each validation and export. Use external observation or a separate setup probe without changing the source or RNG. Capture stdout, stderr, child logs and GPU telemetry. Mirror completed checkpoint files to unique, hash-verified snapshots outside the active run tree. The trainer replaces only its working copy. Preserve the 600-second recipe interval.
5. On a replay mismatch, nonfinite value, identity error or approaching deadline, signal the child early enough for checkpointing. Allow for a full validation interval. Preserve partial output and stop. No automatic fallback. Require all ten epochs, the original single test ledger, verified backup and separate D2 results before updating D5. Top-1 accuracy remains primary with absolute difference ≤0.001 **and** prediction agreement ≥0.999. Macro-F1 is supplementary.

### Precise continuation command

**Proposal only.** Run inside the approved private notebook under a supervising process after the above checks. The supervisor must provide `V1` as the absolute read-only path to the original `tinyfault-d5-m2-seed4-v1` directory and `RAW` as the verified scratch root. Use the original private bootstrap through the environment and initializer gates. The campaign automatically selects resume when exactly one `last.pt` is present. Its required FP32 arguments identify the lineage. The copied recovery receipt prevents a second recovery drill.

The example copies only the committed event prefix through the step-16 pause into the active log. It retains all 370 original observations separately for comparison. The first 20 lines end with the verified pause. The new trainer will recreate its tracking files. Preserve the original Parquet and logs with the parent receipt.

```sh
set -euC
cd /tmp/tinyfault-d5-source
: "${V1:?verified read-only v1 root required}" "${RAW:?verified local audio root required}"
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/src" PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TINYFAULT_GIT_SHA=24e72c4969ab3aeb8bdacb8b95dc627d765dac00 TINYFAULT_GIT_DIRTY=true
test -z "${RANK-}" && test -z "${WORLD_SIZE-}" || exit 1
py=/tmp/tinyfault-d5-cu126/bin/python
rid=M2-s4-81c3fc9d90ac
old="$V1/production/M2/Q2/seed-4"
root=/kaggle/working/tinyfault-d5-m2-seed4-resume-01
run="$root/production/M2/Q2/seed-4"
init="$PWD/m2-initializer-seed-4.pt"
ih=abc438cd3e797c7da6a9ee92b57a74e15fdb60ed6ae58317bb4d5dc7d6dacc3d
ch=ac8bba0f5430bbfb374ec4506237800ef0f9f008e50c62299f0734a85e3c4c5d
check() { printf '%s  %s\n' "$1" "$2" | sha256sum -c -; }
check 72e8f83c268d5b4eb417ab4a7069abe6c8a821085eca47c98fdaa2316ea71cf8 "$V1/SHA256SUMS.txt"
(cd "$V1" && sha256sum -c SHA256SUMS.txt)
check "$ih" "$init"
check 943667c219fabfb1310d6280c5d733aaeb84f5d901233c2f8f85705a91dfdd5e m2-week2-q2.yaml
check 6d9c555b680424c8c20a345f6a3bcfed9a482a78792b32e85a6557fc9d667103 scripts/qat_campaign.py
check "$ch" "$old/checkpoints/$rid/last.pt"
test ! -e "$old/checkpoints/$rid/test_evaluation.json"
test ! -e "$old/result.json"
test -f "$RAW/validation_list.txt"
test -f "$RAW/testing_list.txt"
mkdir "$root"
mkdir -p "$run/checkpoints/$rid" "$run/logs/$rid"
cp "$old/checkpoints/$rid/last.pt" "$run/checkpoints/$rid/last.pt"
cp "$old/recovery.json" "$run/recovery.json"
head -n 20 "$old/logs/$rid/events.jsonl" > "$run/logs/$rid/events.jsonl"
check "$ch" "$run/checkpoints/$rid/last.pt"
check 9b2707a7f26d92bcc0ed411b1ed9844cce8927066bc9cb918fb47a18a6dba601 "$run/recovery.json"
exec "$py" -u scripts/qat_campaign.py \
  --config "$PWD/m2-week2-q2.yaml" --seed 4 --device cuda --data-root "$RAW" \
  --output-root "$run" --backup-root "$root/backups/M2/Q2/seed-4" \
  --fp32-checkpoint "$init" --fp32-checkpoint-sha256 "$ih" \
  --stop-after-seconds 2100 > "$root/stdout.log" 2> "$root/stderr.log"
```

The proposed command was syntax-checked only. No new notebook was submitted. The unchanged fresh-run launcher is unsuitable for this recovery because it targets the original output tree and starts without the retained state.

## Verification record

[CPU audit](../results/week2-m2-q2-s4-cpu-review.Y2Dcjx/audit.py) · [Loader probe](../results/week2-m2-q2-s4-cpu-review.Y2Dcjx/probe.py) · [Timeline reconstruction](../results/week2-m2-q2-s4-cpu-review.Y2Dcjx/timeline.py) · [11 passing infrastructure tests](../results/week2-m2-q2-s4-cpu-review.Y2Dcjx/cpu-tests.log) · [Test selection](../results/week2-m2-q2-s4-cpu-review.Y2Dcjx/run_tests.py) · [Review checksums](../results/week2-m2-q2-s4-cpu-review.Y2Dcjx/SHA256SUMS.txt)

The Mac used Python 3.12.12, torch 2.10.0 CPU and NumPy 2.3.4. The tests covered RNG restoration, sampler continuation and rejection, deterministic precision, configuration controls, timer and atomic-write failure. No training, GPU session, checkpoint write, model scoring or campaign execution occurred. The original source and evidence remain separately verifiable.
