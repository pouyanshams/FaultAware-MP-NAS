# D6 final methodology and dataset resolution

**Production remains blocked.** The candidate directory exists, but 0 of the 4,077 required Speech Commands paths were present. The M2 Q1 seed 1 checkpoint, its full-validation D2 and trained TFLM receipts, and all 60 scheduled trial identities reverified. The revised analysis runs independently against a read-only SQLite snapshot. Methodology revision 2 and production execution both await explicit approval. No production inference, real fault injection, GPU use, or held-out evaluation occurred. [Audit evidence](../results/week2-d6-final-methodology/)

## Dataset discovery

| Check | Finding |
| --- | --- |
| Candidate | `/Users/pouyanshams/Desktop/tinyfault-datasets` is a directory on the macOS data volume. The candidate is neither a separate mount nor a symlink. No symlinks were found beneath it. |
| Contents | CIFAR-10, ToyCar, UCI HAR and MIT-BIH directories, CIFAR-10 and ToyCar ZIP files, and Finder metadata. |
| Required raw files | 4,074 selected speech WAVs, one validation background WAV and two official split lists. |
| Existing / missing / hash mismatches | **0 / 4,077 / 0** at the candidate. Zero files were available to hash. The same inputs were absent at the other inspected data roots. |
| Resolved corpus mount / verified raw fingerprint | Both **null**. The candidate filesystem path does not establish a corpus fingerprint. |
| Archived preprocessing fingerprint | `dc99dc8b7ee01dfaeeb3a225c7235b73ff23529ae84db6d7f5d2941d8c682af4`. The published manifest and checkpoint agree. Compatibility of current raw bytes remains unverified. |

Discovery inspected the dedicated local data trees and recognized Speech Commands locations under the Desktop, Downloads, Kaggle cache and volume roots. The expected files include `validation_list.txt`, `testing_list.txt` and `_background_noise_/exercise_bike.wav` for the 371 generated validation silence examples. The historical private Kaggle mount was outside the local filesystem. The receipt records each missing path, its archived expected SHA-256, the candidate listing, filesystem, symlinks and roots checked. [Dataset verification receipt](../results/week2-d6-final-methodology/dataset-discovery.json)

## Revised decision for approval

**Execution, arithmetic, prediction availability and recovery are independent observations.** A recovered batch can commit a checked rejection. If its diagnostic names one sample, only that sample receives individual attribution. Its neighbors can have unavailable predictions and no individual arithmetic attribution. A null diagnostic sample identifies a batch-scoped rejection. All affected samples remain unavailable. The read-only SQL projection exposes these axes for every sample in a known attempted batch. The trial summary includes the planned denominator even for batches never started. [Sample outcome query](../scripts/m2_d6_sample_outcomes.sql) · [Methodology revision 2](../results/week2-d6-final-methodology/methodology-v2.json)

| Endpoint | Definition |
| --- | --- |
| Injection applications | Count distinct planned Injection IDs with at least one durable application across **all attempts**, including interrupted attempts. Replay can increase the observation count while leaving the unique count unchanged. A registered ID without an observation has unknown application. Report verified coverage over the enumerated complete plan. An exact application rate remains null when any state or the denominator is unknown. |
| Conditional prediction accuracy | Within each trial, correct committed predictions divided by completed predictions. Include partially scored trials with any outputs. A zero-output trial has null accuracy. |
| Trial-level mean and sample SD | Equal weight for each trial with a defined value. Give contributing count, mean, sample SD with divisor `n−1`, and the IDs of trials with undefined accuracy. Mean is null at `n=0`; SD is null at `n<2`. Retain all ten scheduled identities in each condition. |
| FM3 Checked-Arithmetic Rejection Rate | Among scheduled FM3 trials with a nonempty planned persistent mask, count trials with at least one durable checked rejection, divided by all trials in that group. Repeated diagnostics within one trial count once. Report unadjudicated trials and unknown membership, withholding the final rate until resolved. A recorded checked error establishes a trial-level observation. Causality for individual flipped bits remains unknown. |
| Silent Decision Change Rate | Changed decisions divided by completed clean/faulty decision pairs. A changed decision can still be correct. |
| Operational Available-and-Correct Rate | **Secondary endpoint.** Total correct completed predictions in one production condition divided by **44,450** scheduled trial–sample pairs. An unavailable output contributes to the denominator and provides no correct prediction. |
| Recovery rate | Distinct interrupted `(trial ID, batch index)` later committed divided by distinct interrupted batch identities. A batch interrupted twice enters the denominator once. |

All zero-denominator ratios are null. The historical runner's complete-trial statistics remain available as secondary complete-case evidence. The new analysis also accounts for observations that survived an interruption. An event lost before its first durable write cannot be reconstructed as evidence that the application actually happened. An open attempt without a recorded interruption or subsequent retry remains unconfirmed. [Reporting implementation](../scripts/m2_d6_report.py)

## Per-trial reporting schema

Each of the 60 rows carries the canonical trial SHA-256, fault mode, canonical BER, trial index, four status axes, planned samples, scheduled and committed batches, completed/correct/incorrect predictions, missing outputs, and conditional accuracy. It records individually attributed sample rejections, batch-scoped rejection counts, collateral or unattributed batch aborts, original terminal diagnostics, and durable checked attempts. Separate fields count known planned IDs, unique applied IDs, application observations, unknown IDs, plan completeness, interrupted and recovered batch IDs, and paired/changed decisions. Each condition links all ten row IDs and provides trial statistics with explicit contributing counts. [Full synthetic per-trial and condition output](../results/week2-d6-final-methodology/synthetic-trial-report.json)

## Synthetic CPU verification

The existing recovery fixture had 360 scheduled sample attempts, 282 completed predictions (280 correct and 2 incorrect), 39 sample-attributed checked rejections and 39 collateral unavailable samples. It contained 17,321 application observations for 5,832 unique applied Injection IDs. All three distinct interrupted inference batches later committed. These are fixture results.

| Synthetic FM3 condition | Trials with defined accuracy / scheduled | Conditional mean | Checked-arithmetic rejection rate | Secondary available-and-correct rate |
| --- | ---: | ---: | ---: | ---: |
| BER 0.00001 | 10 / 10 | 1.0 | 0 / 10 | 60 / 60 |
| BER 0.0001 | 7 / 10 | 1.0 | 3 / 10 | 42 / 60 |
| BER 0.001 | 0 / 10 | null | 10 / 10 | 0 / 60 |

All **199 CPU tests passed in 112.094 seconds**. The fixture has six samples per trial. The separate denominator test uses the production design of 44,450 scheduled attempts. Golden tests also cover batch-scoped errors, collateral samples without individual attribution, application evidence found only in an interrupted attempt, replay deduplication, unknown application, partial output, accuracy and sample SD. The recovery suite exercises process termination after inference but before atomic result commit and compares the resumed terminal outcomes against uninterrupted execution. [Reporting tests](../results/week2-d6-final-methodology/reporting-tests.log) · [Complete CPU suite](../results/week2-d6-final-methodology/full-cpu-tests.log) · [Orthogonal outcome counts](../results/week2-d6-final-methodology/synthetic-outcome-axes.json)

## Configuration and integrity

The frozen checkpoint `M2-s1-7a740cc56d82`, epoch 10, has SHA-256 `d788cf9d014438012d9b5a75774335890cacb38d52340083ef218196f6f8d14b`. All 173 entries in the original campaign receipt matched. The registered corrected D2 proof still records 4,445/4,445 identical validation predictions with zero accuracy difference. The exact selected D3 receipt (`7f31e8316fdea28e85795294dc975c658cf1a00acee42051964371b63904ae04`) verified the pinned reference comparison on the first 1,000 units and the other 3,445. The six conditions remain FM2/all stored activations and FM3/all stored W/B/Q parameters at BER 0.00001, 0.0001 and 0.001. Each retains its ten original IDs. Analysis reads committed bytes and draws zero masks. [Archive and proof audit](../results/week2-d6-final-methodology/archive-preservation.json) · [Parity and checkpoint audit](../results/week2-d6-final-methodology/model-eligibility.json) · [Frozen identities](../results/week2-d6-final-methodology/trial-identities.json) · [Historical checksum checks](../results/week2-d6-final-methodology/historical-checksums.log)

## Exact commands after approval

The remaining prerequisites are a readable verified official raw corpus, explicit approval of revision 2, separate production authorization, and adequate writable space for the ledger and independent backup. The tested CPU runner uses the registered supplemental proof and the exact validated YAML. Set the four environment variables to actual approved absolute paths. The methodology receipt must identify revision 2 in its authorization reference. The existing runner validates its general approval token and preserves the receipt in campaign provenance. The reporter runs as a separate read-only step so existing receipts stay valid.

```sh
cd /Users/pouyanshams/Desktop/tinyfault
: "${D6_DATA_ROOT:?Set the verified official Speech Commands root}"
: "${D6_OUTPUT:?Set a new output directory}"
: "${D6_BACKUP_DIR:?Set the separate backup parent}"
: "${D6_METHODOLOGY_APPROVAL:?Set the actual revision 2 approval receipt}"
PYTHON="$HOME/miniconda3/envs/mlenv/bin/python"
CONFIG="$PWD/results/week2-d6-preflight/m2-q1-equivalent-review.yaml"
ARCHIVE="$PWD/results/week2-d2-recovery-20261212-v1.GrMfKc/finalize-20261212.YzkT4C/m2-complete-remote-output/tinyfault-d5-m2"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PYTHON" scripts/m2_fault_smoke.py \
  --config "$CONFIG" --campaign-root "$ARCHIVE" --data-root "$D6_DATA_ROOT" \
  --parity "$PWD/results/week2-m1-m2-resolution/m2-trained-tflm" \
  --supplemental-d2 "$PWD/results/week2-m1-d6-readiness/d6-supplemental" \
  --d4-source-receipt "$PWD/results/week2-d4-cpu-20261211/source.sha256" \
  --output "$D6_OUTPUT" --backup-dir "$D6_BACKUP_DIR" \
  --methodology-approval "$D6_METHODOLOGY_APPROVAL" --production-authorized
```

After the ledger and independent archive are sealed, generate the separate revision 2 report. A sealed run can return exit 1 when a trial contains checked rejections. An interrupted run can resume with the same command plus `--resume`.

```sh
"$PYTHON" scripts/m2_d6_report.py --ledger "$D6_OUTPUT/ledger.sqlite3" \
  --output "${D6_OUTPUT}-methodology-v2.json"
```

Production runtime and final trace size remain unmeasured. The analysis code, SQL projection, tests, report and evidence are unstaged. [Audit SHA-256 manifest](../results/week2-d6-final-methodology/SHA256SUMS.txt)
