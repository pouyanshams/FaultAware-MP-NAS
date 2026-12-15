# Week 2 D6 final production preparation

**December 12, 2026, Tehran. Production authorization is pending.** The original experiment remains M2 Q1 validation-median seed 1, with 60 real validation trials. The runner now persists individual events and recovers incomplete batches. The official Speech Commands v0.02 raw mount was unavailable locally, and the statistical treatment of checked failures still requires approval. All execution in this preparation used synthetic CPU fixtures. [Evidence and SHA-256 receipts](../results/week2-d6-final-preparation/SHA256SUMS.txt)

| Readiness item | Status |
| --- | --- |
| DATA READY | **Blocked.** The extracted, verified official raw corpus is absent from the checked local paths. |
| LOGGING READY | **Ready on CPU fixtures.** Durable event, application and terminal outcome records reconcile. |
| RECOVERY READY | **Ready on CPU fixtures.** Abrupt process exits and interrupted backup creation were recovered. |
| METHODOLOGY APPROVED / PENDING APPROVAL | **Pending approval.** The proposed checked-error denominators and reporting policy are documented below. |
| CONFIGURATION READY | **Ready.** The exact semantic config, checkpoint, proof, D3 receipt, split and all 60 trial IDs reverified offline. |
| PRODUCTION AUTHORIZATION PENDING | **Pending.** Zero production inferences, production fault injections, held-out evaluations or GPU jobs. |

## 1. Raw dataset and fixed model identity

The raw corpus was absent under the workspace, the shared dataset root, the prior Kaggle mount path, and the inspected macOS volume and user data roots. The current runner's real no-inference CLI check stopped at the expected missing-corpus error and produced no campaign output. The historical verified Kaggle CPU mount was `/kaggle/input/datasets/pouyanshaams/tinyfault-datasets/raw_archives/speech_commands_v0.02`. Its prior receipt attests the full real validation feature tensor. Current remote access was outside this audit. No dataset was downloaded or transferred.

The launcher accepts a direct or recognized extracted `speech_commands_v0.02` root with `validation_list.txt`, `testing_list.txt`, the official word directories containing the 4,074 selected validation WAVs, and `_background_noise_/exercise_bike.wav` for the 371 generated validation silence examples. The audit evidence lists the exact 4,077 paths and archived hashes. The production guard will hash those files, independently read both official lists, recheck official counts and verify membership of the three frozen speech selections. It reads the test list as metadata and opens zero held-out WAVs. It rejects missing files, paths that escape the corpus and any SHA-256 mismatch. The complete original corpus remains the data source. The previous feature cache has no path through this validator. [Mount probes, missing paths and expected hashes](../results/week2-d6-final-preparation/dataset-mount-verification.json)

| Verified artifact | Value |
| --- | --- |
| Model, profile, seed | M2 DS-CNN, W8/A8, seed 1, validation-selected epoch 10 |
| Run ID | `M2-s1-7a740cc56d82` |
| Best checkpoint SHA-256 | `d788cf9d014438012d9b5a75774335890cacb38d52340083ef218196f6f8d14b` |
| Semantic configuration SHA-256 | `7245a6e5afcddeb5fa293e9e4a3521a69b0a5b39b328193640a770b2d431f2f1` |
| Split SHA-256 | `e2d972b3fa42087e42017a7309b2090d94a064775fa0a96fc792c2ea06bbb39d` |
| Preprocessing SHA-256 | `dc99dc8b7ee01dfaeeb3a225c7235b73ff23529ae84db6d7f5d2941d8c682af4` |
| Quantization SHA-256 | `6b41fe0dec667950ebc630272a3c0113ea6f55f185f7dfc6e183e536e684888d` |
| Original campaign receipt SHA-256 | `e702941bb759f3a12363857e24eb432a6ce0202339aa350ca6b279e705c7928a`, all 173 entries matched |
| Registered supplemental D2 proof SHA-256 | `6d32f90d494cc667611763b1b9c98f0cad0df85672757e50e6f5bdc96b9865d7` |
| Existing D2 and trained D3 evidence | D2 100% prediction agreement, zero accuracy difference. Trained TFLM bit-exact for all 4,445 real examples, with 66,675 sample tensor frames and 22 parameter frames. |

The local frontend matches the recorded pins for librosa 0.11.0, NumPy 2.3.4, SciPy 1.16.3 and soundfile 0.13.1. Exact offline verification loaded the trusted checkpoint and constructed its integer simulator without executing a production forward. The prior proof and archive remain immutable. The YAML used below resolves to the same archived semantic configuration. The historical JSON’s exponent spelling still misparses through the YAML loader, so the launch uses the verified equivalent YAML. [Checkpoint, proof and archive verification](../results/week2-d6-final-preparation/archive-preservation.json) · [Config parser evidence](../results/week2-d6-final-preparation/config-input-verification.json)

## 2. Durable injection recording and recovery

The campaign stores a single-writer SQLite ledger with full synchronization. Its campaign identity binds the checkpoint, config/data fingerprints, quantization and the full ordered trial plan. Resume compares the saved context, including source hashes, environment, approved methodology receipt, raw dataset receipt, and backup destination. Each batch attempt has its own start time, lifecycle phases and recovery flag. Outcomes and the terminal batch pointer commit together in one transaction. Completed batches and trials are reused. A run with checked rejections still archives its evidence and exits 1. Unexpected interruption remains resumable.

| Evidence | Recorded content |
| --- | --- |
| Campaign and trial | Checkpoint and provenance, D2 and data receipts, exact SHA-256 trial identity, fault model, canonical BER, trial index, and NumPy/PCG64 version |
| RNG stream and injection | Stable sample ID for FM2 or null for the FM3 persistent mask, layer/tensor key, storage width, flat entry and bit, initial PCG64 state, SHA-256 seed and zero-based draw index. Injection ID binds the campaign, stream, entry and bit. |
| Application | Attempt identifier and original/altered signed codes. For multi-bit changes in one word, each bit shares the corresponding word’s original and altered codes. FM3 records one logical bit ID per trial and separate application observations when the mask is reused. |
| Inference and outcome | Inference start/finish markers, batch and per-sample integer output SHA-256 when produced, target and clean/faulty classes for completed outputs, checked arithmetic diagnostic with its site and available sample ID, terminal batch disposition, and prior interrupted attempts. |
| Export | SHA-256 over closed ledger and reports. Independent tar archive verifies every member before its SHA-256 receipt is published. Resume can complete a missing export receipt without repeating a committed inference. |

Event chunks committed during an interrupted attempt stay in the ledger. A crash can lose an uncommitted chunk of an incomplete attempt. The interrupted record remains identifiable, and deterministic replay regenerates that attempt with the same logical injection IDs. A checked FM2 interruption within a batch freezes its original outcome and enumerates the remaining planned bits from the original per-sample streams without applying them. Persistent FM3 masks are recorded before evaluation. Checked faults run only through the existing D4 and D2 implementations. [SQLite ledger and backup code](../scripts/m2_d6_ledger.py) · [Runner orchestration](../scripts/m2_fault_smoke.py) · [Raw verifier](../scripts/m2_d6_dataset.py)

## 3. FM3 methodology decision memo

**Approval requested for the definitions in this section.** The B, W and Q mask scope stays intact. A valid flipped code can change a prediction or leave it unchanged. With a corrupted multiplier, D2 rejects a negative signed value. It rejects a requantization shift outside `[-31,30]`, a left shift that exceeds the int32 range, and checked int32 arithmetic failures such as an overflowing accumulation or bias add. Some invalid parameters affect all subsequent inputs sharing a persistent mask. D2 reports the first checked error and aborts the surrounding batch. The ledger retains that diagnostic, gives it the exact sample if D2 supplies one, and records the remaining unscored inputs as collateral batch aborts. With a batch-wide diagnostic, no individual cause is assigned. [D2 arithmetic](../src/tinyfault/integer/arithmetic.py#L141) · [D4 propagation](../src/tinyfault/faults/execution.py#L253)

| Category | Effect on analysis |
| --- | --- |
| Fault application with completed inference | Count the bit once in the application numerator and the sample once as a completed inference. Its actual decision determines correctness and change status. |
| Checked arithmetic rejection | Keep the original planned injection and trial IDs and the scheduled sample denominator. The diagnostic counts as detected. An unscored sample contributes no prediction. |
| Fault applied but batch returns no inference | Keep the observed application and the unscored sample. Treat collateral batch abort separately from the actual diagnostic. The application is no proof of which bit caused an error. |
| Infrastructure or process interruption | Retain its attempt and any committed observations. Keep the same planned denominator and replay the unfinished work. An interruption is no arithmetic rejection. |
| Successfully recovered execution | Count the terminal batch/sample outcomes once under their original identities. The successful continuation also counts in the recovery numerator. |

Proposed formulas use **10 scheduled trials** and **44,450 scheduled trial–sample pairs** per mode/BER condition. Keep both denominators visible. Report undefined denominators as null.

| Quantity | Proposed formula |
| --- | --- |
| Injection application rate | Distinct planned bit IDs with an observed application in at least one terminal attempt ÷ distinct planned bit IDs. FM3 counts each persistent bit once per trial. |
| Inference completion rate | Completed trial–sample predictions ÷ 44,450 scheduled trial–sample pairs. |
| Checked rejection rate | Trials with at least one terminal checked error ÷ 10. Also report explicitly attributed samples ÷ 44,450 and separate counts for batch-wide and collateral events. |
| Prediction accuracy | Correct predictions ÷ completed predictions for the stated unit. Report the original fully scored trial mean and sample SD with the number of contributing trials. If approved, publish correct and available predictions ÷ 44,450 as a separate operational endpoint. |
| Fault detection rate | FM3 trials with a nonempty mask and a checked rejection ÷ FM3 trials with a nonempty mask. Report clean-to-faulty decision changes among pairs with both outputs separately. The diagnostic does not identify every causal bit. |
| Recovery rate | Distinct interrupted batch IDs that later committed ÷ distinct interrupted batch IDs. Repeated crashes of one batch count once here. |

The current runner retains raw outcomes and labels the existing complete-trial statistics with their denominators. It does not apply the proposed new estimands. Approval should settle batch-scoped rejection handling, the primary quality and reliability reporting, and any additional operational endpoint. Keep the fixed batch evaluation, checked int32 arithmetic, all mask sites and all original trial identities. No redraws or substituted experiments. [Machine-readable methodology proposal](../results/week2-d6-final-preparation/methodology-proposal.json)

## 4. Synthetic CPU end-to-end and recovery evidence

The test used the production orchestration, real frozen trial IDs, real D4 RNG and checked D2 inference on a small synthetic graph and six synthetic validation examples. It exercised normal YAML parsing, the signed synthetic supplemental/verifier code, hashed WAV/list path validation, the ledger, checked rejections, resume and archive export. Synthetic cohort, checkpoint, and D3 stand-ins were explicitly supplied by the test harness. All production artifact checks were offline and separate.

| Forced process exit | Durable state when stopped |
| --- | --- |
| Before any injection | One attempt and zero terminal batches or recorded applications. |
| After the first application | The first application persisted. The interrupted batch had no terminal record. |
| During inference | Earlier committed batches and observed applications persisted. The active batch had no terminal result. |
| After inference, before batch commit | The finished inference marker persisted and no terminal outcome was fabricated. |
| During archive creation | All 180 batch results remained intact. The next run verified a new archive without replaying any trial. |

Reconciliation matched all **60** frozen identities, **180** terminal batches and **360** sample outcomes. The fixture recorded **5,832** distinct planned bit IDs and **17,321** application observations including reused FM3 masks and interrupted attempts. It retained **282 completed predictions, 39 explicit checked rejections and 39 collateral batch aborts**. Four interrupted inference attempts resulted in three recovered batch identities because one batch was interrupted twice. The backup interruption occurred after inference was complete. The uninterrupted fixture reproduced the exact planned injection rows, terminal application rows, per-sample dispositions and output hashes. Restarting the finished run left the database and archive SHA-256 unchanged. These numbers are fixture evidence only. The full CPU suite passed all **194 tests** in **121.196 seconds**, including the three new recovery, path integrity and launch guard tests. [Recovery tests](../results/week2-d6-final-preparation/recovery-tests.log) · [Synthetic measurements](../results/week2-d6-final-preparation/synthetic-recovery/fixture-test-results.json) · [Ledger reconciliation](../results/week2-d6-final-preparation/synthetic-recovery/campaign/reconciliation.json) · [Full CPU tests](../results/week2-d6-final-preparation/full-cpu-tests.log)

## 5. CPU resources and remaining launch blockers

The real plan has 45 batches per 4,445-input pass at batch size 100, 4,445 clean baseline samples, and 266,700 scheduled faulted samples. The existing D4 decision capture also reruns the clean path inside each fault trial. The nominal input-code plus label cache is 2,213,610 bytes, before tensor and process overhead. Production peak RAM and runtime remain unmeasured. The historical preliminary 1,000-sample parity without faults took 36.16 seconds. A prior real Kaggle CPU validation feature job emitted its first buffered progress after 187.58 seconds. Neither measures injected execution with the new persistent logging.

The uninterrupted six-sample CPU fixture took 16.90 seconds including process startup, validation, tracing, and backup. Backup-only recovery took 3.08 seconds. Its database was 2,510,848 bytes, and its compressed backup was 976,599 bytes. Those fixture measurements cannot establish real-model runtime. The frozen real FM2 scope implies about 25.63 million expected individual injection events at BER 0.001 alone across ten trials, before counting lower BERs, FM3, and application histories. The local system volume showed about 1.9 GiB free near the end of preparation. Select a writable volume with room for the database and journals plus a separate backup destination. Production trace size and injected throughput need measurement under the actual workload. The runner no longer emits the earlier assumption-based GPU-hours projection. CPU D6 uses zero GPU hours. [Historical resource data](../results/week2-d6-preflight/resource-estimates.json) · [Measured fixture and resource evidence](../results/week2-d6-final-preparation/resource-evidence.json)

The remaining blockers are a verified readable raw mount, suitable output and backup storage, approval of the checked-error methodology, and separate production authorization. Once the mount is available, run the read-only integrity command below and retain its stdout receipt in the new campaign’s parent. The production command repeats the raw integrity verification and embeds it in provenance.

## 6. Exact command after approval

Set `D6_DATA_ROOT` to the verified raw root, `D6_OUTPUT` to a new absolute directory on the selected writable volume, `D6_BACKUP_DIR` to the separate backup parent, and `D6_METHODOLOGY_APPROVAL` to the absolute path of a receipt for the actual authorization. The receipt must have `approval` equal to `D6-M2-Q1-checked-arithmetic-methodology`, Boolean `approved` equal to true, and a nonempty `authorization_reference`. No production approval receipt was created in this audit.

```sh
cd /Users/pouyanshams/Desktop/tinyfault
: "${D6_DATA_ROOT:?Set the verified raw corpus mount}"
: "${D6_OUTPUT:?Set a new campaign output directory}"
: "${D6_BACKUP_DIR:?Set a separate backup directory}"
: "${D6_METHODOLOGY_APPROVAL:?Set the approved methodology receipt}"
PYTHON="$HOME/miniconda3/envs/mlenv/bin/python"
CONFIG="$PWD/results/week2-d6-preflight/m2-q1-equivalent-review.yaml"
M2_ARCHIVE="$PWD/results/week2-d2-recovery-20261212-v1.GrMfKc/finalize-20261212.YzkT4C/m2-complete-remote-output/tinyfault-d5-m2"

# Read-only check. Keep its JSON stdout when the mount is readable.
"$PYTHON" scripts/m2_d6_dataset.py --config "$CONFIG" --data-root "$D6_DATA_ROOT"

# Production, only after authorization and a successful integrity check.
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PYTHON" scripts/m2_fault_smoke.py \
  --config "$CONFIG" \
  --campaign-root "$M2_ARCHIVE" \
  --data-root "$D6_DATA_ROOT" \
  --parity "$PWD/results/week2-m1-m2-resolution/m2-trained-tflm" \
  --supplemental-d2 "$PWD/results/week2-m1-d6-readiness/d6-supplemental" \
  --d4-source-receipt "$PWD/results/week2-d4-cpu-20261211/source.sha256" \
  --output "$D6_OUTPUT" \
  --backup-dir "$D6_BACKUP_DIR" \
  --methodology-approval "$D6_METHODOLOGY_APPROVAL" \
  --production-authorized
```

Use the identical production command with `--resume` after an interruption if the output directory was initialized. The runner skips committed work and verifies immutable artifacts. A fresh directory is required for a new campaign. A completed ledger with exit 1 can contain checked-arithmetic outcomes. Review `reconciliation.json`, the archived ledger and the SHA-256 receipt before interpreting that exit as an infrastructure failure.

Changes are limited to the D6 runner, two D6 operational modules, its CPU tests, this report, and the ignored evidence directory. D1–D5 sources, frozen configurations, original checkpoints, archive members and historical records remain intact. Everything is unstaged, uncommitted and unpushed.
