# TinyFault Week 2 closeout decision

## D7 weekly briefing · 14 December 2026

**Keep Week 2 open.** The 2 December [original plan](../../week2-plan.md) requires all seven deliverables. The [evidence index](week2-progress-evidence.json) pins its SHA-256 and the private receipts. No exception to a failed gate is assumed. The objective was configurable folded QAT, checked integer inference matching host TFLite Micro, 50 quantized models and a reproducible fault library for Week 3. Board measurements, mixed-precision allocation and full sensitivity campaigns remain later work.

| Gate | Decision | Evidence and consequence |
| --- | --- | --- |
| D1 | INCOMPLETE | Widths and folding implemented. Real FP32 comparisons exceed the absolute limit on M1, M2, M3 and M5. |
| D2 | INCOMPLETE | 38/39 pass on reviewed evaluation paths. Only 9/39 original float comparisons pass. M4 Q1 seed 1 misses agreement. Eleven slots lack final evidence. |
| D3 | BLOCKED | Verified four trained Q1 medians. M1 needs five completed compatible Q1 seeds. |
| D4 | COMPLETED | All seven v1 unit criteria pass. Scope limits appear below. |
| D5 | INCOMPLETE | 39/50 verified. Both M3 and M5 miss Q1 quality after review. |
| D6 | COMPLETED | Approved Revision 3 CPU pilot preserved with independent archive evidence. The original Week 3 GPU sizing request remains outstanding. |
| D7 | COMPLETED | This briefing records outcomes, deviations, resource evidence and campaign implications. Historical billing is unavailable. |

**Resource accounting.** The nine M2 T4 runs report 12,191.82 engine seconds (3.387 h), including CPU work. M1 v4 ran 252.91 s from first engine start to failure. The four recorded notebook console durations for M1 v2–v4 and M2 total 4.474 h, including setup and teardown. These measurements overlap. Two T4s were enumerated on the successful runtime preflights and one exposed to the worker. Neither duration measures billed GPU hours. D6 and this continuation used zero GPU hours.

**Week 3 decision.** Prioritize M2 Q1 for planning only. Resolve its folding and D2 interpretation before sign-off. Hold M1 for stability and parity, M4 for D2, and M3/M5 for quality. The pilot cannot establish sensitivity beyond its own checkpoint. No production or GPU job, D6 rerun or new held-out evaluation was run in this review.

**Decision needed.** The one ready production request is a fresh M2 Q2 seed 4. Reserve M1 authorization until a bounded validation-only stability study succeeds. Record an explicit scientific decision on D1, independent D2 evidence, and the two failed Q1 cohorts. Simply filling the missing slots cannot satisfy the original plan.

---

## D5 and D2 by model and seed

Every cell below is a seed disposition. **P** means completed with the original D2 pass, **R** completed with a supplemental deployment-aware pass, **F** completed with a failed D2 comparison, **B** blocked after interruption and **–** not started. M1's nine unstarted slots share its production block. Q1 is W8/A8 and Q2 W4/A8.

| Model | Profile | 0 | 1 | 2 | 3 | 4 | Completed | FP32 validation | Integer validation mean ± sample SD | Δ vs FP32 |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| M1 CIFAR-10 ResNet8 | Q1 | B | – | – | – | – | 0 | .894560 | — | — |
| M1 | Q2 | – | – | – | – | – | 0 | .894560 | — | — |
| M2 Speech Commands V2 DS-CNN | Q1 | R | R | R | R | R | 5 | .933948 | .933228 ± .001671 | −.000720 |
| M2 | Q2 | R | R | R | R | – | 4 | .933948 | .915523 ± .007755 | −.018425 |
| M3 ToyADMOS ToyCar autoencoder | Q1 | R | R | R | R | R | 5 | .830460 | .808915 ± .005071 | −.021545 |
| M3 | Q2 | R | R | R | R | R | 5 | .830460 | .810713 ± .044301 | −.019746 |
| M4 UCI HAR CNN | Q1 | P | F | P | P | P | 5 | .966584 | .963088 ± .014899 | −.003496 |
| M4 | Q2 | P | P | P | P | P | 5 | .966584 | .965363 ± .006684 | −.001220 |
| M5 MIT-BIH CNN | Q1 | R | R | R | R | R | 5 | .365619 | .351010 ± .028154 | −.014609 |
| M5 | Q2 | R | R | R | R | R | 5 | .365619 | .346313 ± .031951 | −.019306 |

M2 Q2 compares four completed runs with the five-seed FP32 reference. No missing value is imputed. No complete Q2 mean crosses the five-point review trigger. Q1 requires a five-seed drop no greater than .01. M2 and M4 meet the mean criterion even with M4's outlier included. [Progress tables](week2-progress-report.md) also retain the original one-time test results. No test result informed development.

The [audit script](../scripts/week2_closeout_audit.py) verified the original Parquets against seed backups, selected model hashes, same-seed initializers, resolved and scientific configuration identities, committed test ledgers, split and preprocessing identities and source/environment fields. It recomputed means and sample SDs. D5 uses immutable per-seed Week 1-format Parquets across two roots. A single final 50-row table still awaits completion. Final aggregation must retain original and reviewed D2 fields separately.

### D2 interpretation

The frozen rule is agreement ≥.999 and absolute metric difference ≤.001. The M3 adaptation requires ≥.999 windows within one code at every coordinate, mean tie-aware machine ranking agreement ≥.999 and mean AUC difference ≤.001. The first audit label for M3/M5 incorporated later revalidation. The updated index preserves it as `prior_matrix_d2_status`. Each `archived_d2_status` now follows its original `d2-agreement.json`.

All 29 M2/M3/M5 original float comparisons missed at least one gate. Preserved supplementary comparisons matched every prediction or qualifying window and ranking with zero metric gap. Counts per seed are 4,445 M2 examples, 418,540 M3 windows from 1,231 clips, and 9,709 M5 beats. M2 Q2 seed 3 retains its one-count legacy replay drift. The [corrected forward](../src/tinyfault/qat/deployment.py) shares integer operations with D2, especially the M2 kernels. This verifies consistency but limits independence. Under a literal original float comparison, 30 runs still fail. Retain the paired evidence and specify the accepted comparison before closure. Trained host parity supplies independent evidence for the four selected Q1 medians only.

### M4 Q1 seed 1

The original result is **1,450/1,453 (99.7935%)** with absolute macro-F1 difference **.0006803661**. The second criterion passes. All three are validation windows labeled SITTING. The `train` component identifies the source HAR partition. Indices are zero-based. Only SITTING and STANDING scores are shown, in that order. Argmax breaks a tie toward SITTING.

| Index | Frozen ID | Float QAT codes → integer codes | Prediction change | First convolution witness, direct → fixed code |
| ---: | --- | --- | --- | --- |
| 711 | `subject/21/train/4013` | (38,38) → (37,39) | sitting → standing | −127 → −126 |
| 719 | `subject/21/train/4021` | (40,39) → (39,40) | sitting → standing | −123 → −122 |
| 1320 | `subject/28/train/6492` | (19,21) → (20,20) | standing → sitting | −112 → −111 |

The [validation probe](../scripts/week2_validation_review.py) reproduced all three using identical input codes. Independent scalar calculations recovered one first-layer discrepancy per case. For index 711 the accumulator 348 scales directly to 1.4963404. The Q31 high multiply rounds to 192, then a seven-bit right shift rounds 1.5 to 2. Adding −128 yields −126. The other two cases have the same double-rounding mechanism.

On common inputs the max pools added zero differences. Layer 6 averages 32 signed input codes, rounds on that lattice, then requantizes to a different scale. It introduced 24, 25 and 30 local differences respectively. Replacing each successive prefix with recorded integer codes and keeping the remaining float computation first flipped all three decisions at layer 6. The output affine added no local differences on these three. Rounding just the signed mean in a temporary hook fixed 711 and 1320 but left 719, giving 1,452/1,453. This is diagnostic only. The evidence supports numerical rounding and accumulation through the network, without a change of input order or execution mode. Keep the original result. Review pooling against an independent reference across all M4 profiles before considering any evaluation amendment.

## M1 stability and recovery

M1 v2 and v3 failed GPU preflight. Version 4 reached 1,056 logged updates but committed only epoch 2, step 704. Validation accuracy was .0972 then .1000. The restored model predicted class 2 on every validation image in the retained probe. The missing epoch-3 snapshot required shift 56 at `stacks.0.first.0`, channel 1, against maximum 30. There is no completed ledger or scientifically justified resume from that collapsed state.

Three bounded CPU traces reproduced byte for byte from the seed-0 FP32 initializer and copied last checkpoint. The first **same-batch** loss increase already occurs at update 1. The table isolates which new weights were visible when rescoring that batch with the same observers. The largest update by L2 norm was `stacks.2.first.0` on all four steps. The extra forward passes ran on copies and the four original trace rows still matched byte for byte.

| Step | Raw gradient L2 | No update | Only largest layer | All other layers | Full SGD update | CUDA loss before update |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.76 | .2068 | .1627 | .2196 | .2162 | .2067 |
| 2 | 10.82 | .3061 | .2043 | .4775 | .7873 | .2971 |
| 3 | 28.76 | .8057 | .9400 | 2.6207 | 5.1542 | .7586 |
| 4 | 141.92 | 5.0561 | 13.6323 | 6.4722 | 13.4861 | 4.4329 |

The earliest reproducible mechanism is interacting SGD updates in the folded QAT network. By step 4, updating that convolution alone suffices for most of the same-batch jump. Static certification still held. A single first-step loss increase alone would be weak evidence. The progression, gradient norm reaching 126,209 at step 11, and independent early CUDA losses make the pattern material. Finite fold gains, exactly preserved fixed biases and valid initial weights do not rule out conditioning or STE effects. These controls do not identify the first CUDA outlier.

The epoch-2 latent peaks were already 315,621 in the stem and 1,020,728 in the second stack. At resumed CPU step 705 the stem scale went from 1.584 to 507.019 and a channel-5 left shift of 15 lost its static bound. At step 745 the gradient norm reached 3.759×10¹². The critical weight started at .49625 within its range, received −1.923×10¹² and reached 1.902×10¹⁰. The layer update norm 3.380×10¹⁰ follows momentum SGD at LR .009890738. The [residual analysis](week2-m1-d6-readiness-report.md) shows main and shortcut gradients summing exactly. Amplification was in the folded convolution path. No broken residual sum, corrupt optimizer, or bias-conversion failure was demonstrated. Keep the int32 guards.

The isolated norm-10 control improved the archived 48-update integer accuracy from 12.06% to 63.16% but agreement was only 96.44%. Clipping after damage failed certification and fixed EMA produced zero gradients and chance accuracy. **Reject both for production.** Seek separate approval for a validation-only comparison starting at the FP32 initializer, following the first clipping refresh and epoch-3 boundary. Predeclare unchanged D2 and Q1 criteria, record gradient and momentum norms, observer scales, saturation and per-channel bounds, and stop on nonfinite values, lost certification or collapse. A norm cap is a recipe change. Require a reviewed candidate and separate production approval before a new cohort.

## M3 and M5 Q1 quality review

Paired validation comparisons use all five seeds. The corrected QAT and integer columns coincide. Original QAT uses the stored floating forward. The FP32 checks reproduce each published validation score. M3 uses cached validation frames, one score per clip and equal machine weighting. M5 uses all five prediction columns for false positives and negatives with N/S/V/F macro averaging.

| Model | FP32 mean ± SD | Original QAT mean ± SD | Corrected QAT and integer mean ± SD | Paired integer change by seed 0–4 |
| --- | --- | --- | --- | --- |
| M3 | .830460 ± .005344 | .808876 ± .005020 | .808915 ± .005071 | −.02019, −.01450, −.01074, −.03246, −.02982 |
| M5 | .365619 ± .024791 | .352270 ± .028789 | .351010 ± .028154 | +.00991, −.04052, −.02274, −.03083, +.01113 |

| Validation breakdown | FP32 | Original QAT | Corrected QAT and integer |
| --- | ---: | ---: | ---: |
| M3 machine 01 AUC | .828615 | .814511 | .814519 |
| M3 machine 02 AUC | .878917 | .869886 | .869972 |
| M3 machine 03 AUC | .725431 | .696206 | .696120 |
| M3 machine 04 AUC | .888876 | .854900 | .855046 |
| M5 N F1, 9,496 beats | .919730 | .883953 | .883844 |
| M5 S F1, 6 beats | .013488 | .001899 | .002265 |
| M5 V F1, 202 beats | .525967 | .512416 | .506532 |
| M5 F F1, 3 beats | .003292 | .010813 | .011398 |
| M5 Q F1, 2 beats, excluded from mean | .000000 | .000000 | .000000 |

M3 has no frozen classification threshold. Original QAT versus integer averaged 85.095% qualifying windows and 99.884% ranking agreement. The AUC gap predates the final integer evaluation and appears in every seed. Inspect validation reconstruction residuals and clipping by machine, particularly 04 and 03, before a proposed recipe trial.

M5 original QAT versus integer agreement averaged 98.191%, and FP32 versus integer averaged 90.298%. The largest average F1 loss is N, with a large N decrease in seed 3 and V decrease in seed 1. S and F have very little support. Preserve the split and class weights and inspect those confusion shifts before considering any training amendment. The paired change SDs are .009431 for M3 and .023790 for M5. Both are measured QAT-associated losses. The comparison cannot separate weight quantization, folding, optimization and checkpoint selection, or establish uniform degradation for M5. No seed exclusions or alternate thresholds are warranted.

## D1, D3 and D4 verification

**D1.** The [original folding audit](week2-d1-technical-report.md) contained 170 affine/BN pairs and 4,345 layer rows. All seven files matched their receipt and were copied from temporary storage to `results/week2-closeout-20261213/d1/`. The FP64 oracle supports the formula. FP64 coefficient construction followed by FP32 storage did not reliably resolve rounding amplification. The unchanged output limit is max absolute error ≤1e−5.

| Model | Real validation probe per seed | Maximum absolute FP32 error | Decision |
| --- | --- | ---: | --- |
| M1 | 128 images | 6.29425e−5 | Fail |
| M2 | 4,445 retained MFCC tensors, batch 100 | 3.05176e−5 | Fail |
| M3 | 8 clips, 2,720 windows | .0112181 | Fail |
| M4 | 64 windows | 3.21865e−6 | Pass on probe |
| M5 | 256 beats | 1.90735e−5 | Fail |

The new M2 probe used hash-checked real validation features and the published ID order, including scheduled silence. Counts above tolerance for seeds 0–4 were 464, 212, 299, 343 and 341 examples. No D6 checkpoint inference was involved. Keep the failed results visible while investigating coefficient storage and operation order. A scale-relative replacement would require a decision on methodology.

The CLI supports per-layer W2/4/8 and A4/8/16. The implementation uses symmetric per-channel weights, 100 MSE candidates refreshed each epoch, fixed folded biases converted to int32, activation EMA .99, symmetric A16, and STE gradients. The plan requires A16 QAT capability. It does **not** specify blanket A16 deployment certification or an A16 parity cohort. Production integer validation still requires safe bounds per operator and channel. Arbitrary width combinations completing end to end are unproven.

**D3.** Median selection was recomputed from full cohorts, sorted by integer validation then seed. The pinned runner, selected IDs, FlatBuffers, provenance and tensor mismatch counts verified. The runner is the host reference int8 build at TFLM `330b1747c9d51c0e394f51a2a34ff42deb9b95f5` with double rounding. Each receipt records exact intermediate and final codes and prepared parameters.

| Model | Q1 median seed / epoch | Frozen units | Invocations | Parameter frames |
| --- | --- | ---: | ---: | ---: |
| M2 | 1 / 10 | 1,000 | 1,000 | 11 |
| M3 | 0 / 20 | 1,000 clips | 340,000 | 10 |
| M4 | 4 / 1 | 1,000 | 1,000 | 8 |
| M5 | 4 / 9 | 1,000 | 1,000 | 10 |

M2's additional 3,445-input receipt is supplemental. M1's preliminary 1,000-image pass used zero optimizer updates. The original plan places parity before continuing full runs, while a trained median requires the full Q1 cohort. Preserve that sequencing deviation and gate further M1 expansion on actual Q1 parity. M4's median cannot resolve seed 1's D2 gap.

**D4.** All five [library modules](../src/tinyfault/faults/), the original tests and technical report match the frozen source manifest. The 17 fault tests passed. FM1 selects one entry and bit per input, FM2 generates independent transient flips, FM2b OR-combines overlapping Poisson bursts before XOR, FM3 holds flips on W/B/Q, FM4 holds stuck cells on W/B/Q and FM5 holds stuck cells in A. Signed words use width-limited two's complement. The trial hash, sample and tensor substreams, PCG64 schedule, restoration, replay and event logging remain unchanged.

- Zero identity, stuck values, repeatability, shortcut versus recomputation and post-clamp placement before downstream consumers passed. For FM2/3/4/5 the two-sided binomial p-values were .93024, .52359, .01327 and .72619 at .001 over 1.6 million bits each. All exceed .01. Burst lengths 2/3/4 occurred 1,481/1,502/1,484 times, p=.91701.
- Clean static bounds cover dot-product prefixes, bias, left shifts and storage. Faulted operations use checked paths and fallbacks. Invalid multipliers, unsupported shifts and actual overflow reject. The library preserves corrupted storage extrema and logs guard events. It does not silently clamp invalid arithmetic to create predictions.
- Certification is limited to the seven unit criteria. FM2b intentionally rejects one-bit filtering to preserve contiguous lengths. A literal universal fixed-bit requirement needs clarification. Full sensitivity, all faulted ranges and hardware execution are outside this result.

## D6 preservation and scientific findings

The [approved Revision 3](week2-d6-methodology-approval.md) pilot is closed. The selected M2 Q1 seed 1 epoch 10 had clean accuracy .93295838. The compact audit matched the Kaggle report to the independent Mac analysis, the terminal and per-trial receipts, the outcome and fault cross-checks, the seven member digests and the 4,778,027,959-byte archive size. SHA-256 from both archive receipts is `b333de56bd04d4d1029216d6d6130b82b25519c34ac47fabb6e000b8aad5ec16`. This continuation did not reopen the large archive, execute D6, or regenerate masks. The [retained report](../results/week2-d6-production-20261213/direct-retention/final-scientific-report.md) and verified reconciliation take precedence over stale monitor files and unsuccessful redundant audit logs.

**60 finalized trials, 2,700 committed batches, 266,700 dispositions, zero unresolved.** There were 182,245 predictions and 84,455 unavailable observations, comprising 855 sample-attributed rejections and 83,600 other observations from affected batches. All 28,455,983 planned injection identities have application evidence. There were 28,568,095 applications across attempts. No production interruptions occurred, so the recovery rate is undefined. Runner exit 1 is retained alongside the sealed archive and complete ledger.

| Mode | BER | Availability | Conditional accuracy | Correct / scheduled | Scheduled / timed s | Predictions / timed s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FM2 | 1e−5 | 100% | .929696 | .929696 | 26.78 | 26.78 |
| FM2 | 1e−4 | 100% | .888751 | .888751 | 26.05 | 26.05 |
| FM2 | 1e−3 | 100% | .429021 | .429021 | 12.15 | 12.15 |
| FM3 | 1e−5 | 90% | .838095 | .754286 | 41.82 | 37.64 |
| FM3 | 1e−4 | 20% | .520810 | .104162 | 54.75 | 10.95 |
| FM3 | 1e−3 | 0% | undefined | 0 | 73.83 | 0 |

FM2 accuracy declined with BER. FM3 rejection affected 1/8, 8/10 and 10/10 nonempty-mask trials. The two empty-mask trials remain in accuracy accounting. The highest FM3 BER yielded no predictions. Faster early rejection does not imply useful throughput. The batch timer excludes mask planning, final commit and export. End-to-end CPU time through sealing was 4 h 52 min 18 s. Size future GPU work as the sum over conditions of scheduled observations divided by measured end-to-end observations per GPU-second, then divide by 3,600. Workload and GPU measurements are missing. No numeric GPU projection follows from this CPU run.

The original collector PID 30438 with caffeinate PID 30439 was still live at inspection. It had an open connection and no open archive output. Its stale parent-directory monitor predates the independent transfer. All required transfer receipts reconcile under `direct-retention/`. No process was terminated and no partial file was removed.

## Execution and authorization

**No commands in this section were launched against production.** Local hardware is Apple M4 with 10 CPU cores, 16 GiB RAM, 8 Metal GPU cores, about 19 GiB free and no CUDA. Kaggle reported 108,000 GPU seconds allowed, zero used and zero reserved at the check. This snapshot does not guarantee allocation or establish past billing. Recheck before any approved session.

Kaggle listed M1 ERROR with 23 output files and only Q1 seed 0 state. M2 COMPLETE had 174 files and nine backups. The time-limit record names Q2 seed 4 next with −116 seconds remaining. No later local production state or alternate completed slot was found. The [index](week2-progress-evidence.json) contains the launch hashes, all six relevant initializer identities, quota snapshot and source package receipts. Both isolated source trees reproduced their source hash and all four resolved configuration digests. The live CUDA runtime and raw speech mount must be checked on the worker.

### Shared private worker preparation

Use separate fresh workers for the two archives under `results/week2-qat-production-20261211/provenance/`. Restore the verified `m1-d5-source.zip` or `m2-d5-source.zip` to `/tmp/tinyfault-d5-source` with the original private notebook bootstrap, checking the package and every FILES.json member. Use the bootstrap only through runtime verification. **Do not run the archived cohort loops.** Preserve the published manifest bytes and the original one-visible-T4 environment. Allow at least the original 1 GiB free working-volume check plus space for runtime setup, output retention and transfer. Historical T4 memory was 15,360 MiB.

```sh
cd /tmp/tinyfault-d5-source
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 UV_NO_CONFIG=1
export TINYFAULT_GIT_SHA=24e72c4969ab3aeb8bdacb8b95dc627d765dac00 TINYFAULT_GIT_DIRTY=true
py=/tmp/tinyfault-d5-cu126/bin/python
```

The bootstrap installs Python 3.12.12 and `results/week1/m2/resolved-linux-cu126.txt` into that environment. Require PyTorch 2.10.0+cu126, CUDA 12.6, strict FP32 and deterministic operations. Original source and environment SHA-256 values are `e2186fc5d02678f4c3b9ba36d0d30dc3b62ce67aad2788dc26fa9d6606bc2640` and `9734c8a75bda4e04593672c403e81e0baceb0dc5e0fb0cff9ea7821abdf64663`. Revalidate the actual source and environment. Never assign those hashes to amended code.

### Decision 1 · M2 Q2 seed 4 only

Request one fresh private T4 run. Use the original private Speech Commands mount at `/kaggle/input/datasets/pouyanshaams/tinyfault-datasets/raw_archives/speech_commands_v0.02` and the published M2 FP32 notebook output. The [bootstrap](../results/week2-qat-production-20261211/provenance/m2-notebook-body.py) restores both manifest files from the verified FP32 archive and extracts `m2-initializer-seed-4.pt`. The [guarded launcher](../results/week2-m1-m2-resolution/m2-q2-seed4-launch.sh) expects that file beside `m2-week2-q2.yaml`. Place the launcher in the code root. The verified initializer SHA-256 is `abc438cd3e797c7da6a9ee92b57a74e15fdb60ed6ae58317bb4d5dc7d6dacc3d`.

```sh
sh m2-q2-seed4-launch.sh --authorized-new-seed-4
```

W4/A8, Adam .0001 constant, 10 epochs, batch 100. Prior Q2 engine durations were 21.08–21.56 minutes. Console intervals between Q2 launches and aggregation were 23.44–23.92 minutes. The worker budget is 2,700 seconds plus setup and transfer. Cold startup may take longer. If paused, preserve and verify the new recovery state. The original workflow has no seed-4 resume point. Verify step 15→16, integer selection, one committed final ledger, the independent seed archive and new Parquet. The archived bundle runs the original comparator. Preserve it and generate a separate corrected validation proof on the 4,445 frozen features if needed. Do not mix the new slot into the immutable nine-seed directory.

### Decision 2 · M1 still blocked

No approval to run M1 is requested now. After a successful study, obtain separate approval for Q1 seeds 0–4, then Q2 seeds 0–4. The following is the **original recipe command template** for one slot. If a method changes, create a separately versioned source and cohort and revalidate the commands and hashes before use. Do not resume the failed original. The unchanged recipe is SGD .01 cosine to zero, momentum .9, kernel weight decay .0005, 30 epochs, batch 128, 600-second checkpoints. Two observed epoch intervals were 121.37 and 109.17 seconds. At that pace 30 epochs would take roughly 55–61 minutes per seed, 9.1–10.1 hours for ten sequential seeds before final checks, startup and transfer. This is a scheduling extrapolation from interrupted Q1. There is no measured full M1 or Q2 runtime.

Use the same-seed `best.pt` extracted from the original verified archive at `/tmp/tinyfault-d5-source/checkpoints/<run_id>/best.pt`. Set `profile` to Q1 or Q2 and `seed` to one of 0–4 for each approved slot. The original ZIP contains only root-level `m1-week2-q1.yaml`. For Q2, stage the independently verified root-level `m1-week2-q2.yaml` from `results/week2-closeout-20261213/m1/`. It extends `configs/m1_resnet8.yaml` and specifies W4/A8. Do not edit the Q1 file. Use the actual mounted CIFAR parent of `cifar-10-batches-py`.

```sh
set -eu
case "${profile:?}" in Q1) cfg=m1-week2-q1.yaml ;; Q2) cfg=m1-week2-q2.yaml ;; *) exit 2 ;; esac
case "${seed:?}" in 0|1|2|3|4) ;; *) exit 2 ;; esac
raw=/kaggle/input/tinyfault-datasets/raw_datasets/cifar10
root=/kaggle/working/tinyfault-d5-m1-new
slot="M1/$profile/seed-$seed"
run=$("$py" -c 'import json,sys; print(json.load(open("results/week1/campaign-audit.json"))["M1"]["per_seed"][int(sys.argv[1])]["run_id"])' "$seed")
sha=$("$py" -c 'import json,sys; print(json.load(open("results/week1/campaign-audit.json"))["M1"]["per_seed"][int(sys.argv[1])]["checkpoint_sha256"]["best.pt"])' "$seed")
test ! -e "$root/production/$slot" && test ! -e "$root/backups/$slot" || exit 2
"$py" -u scripts/qat_campaign.py --config "$cfg" --seed "$seed" --device cuda \
  --data-root "$raw" --fp32-checkpoint "$PWD/checkpoints/$run/best.pt" \
  --fp32-checkpoint-sha256 "$sha" --output-root "$root/production/$slot" \
  --backup-root "$root/backups/$slot" --stop-after-seconds 10790
```

The time limit is a ceiling for one fresh slot, subject to remaining session time. Preserve each result and independent backup before proceeding. Use the same frozen source and environment across a cohort. After all five Q1 seeds pass provenance checks, restore the campaign tree under the new local root shown below. Sort by validation then seed and take row three via the existing script. Require the exact 1,000 selected images, no mismatch in any tensor and all prepared parameters equal.

```sh
# From the Mac repository root, after the completed cohort is restored
p="$HOME/miniconda3/envs/mlenv/bin/python"
root=results/tinyfault-d5-m1-new
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$p" -B scripts/qat_median_parity.py \
  --config results/week2-closeout-20261213/m1/m1-week2-q1.yaml \
  --campaign-root "$root" --data-root ../tinyfault-datasets \
  --runner results/week2-d3-preliminary-20261211/tflm-reference \
  --output "$root/final-d3/M1"
```

The selection digest begins `f576e47448f7` and the runner digest begins `5b8e51dae868`. Both verified, as did schema loading. Docker listed the original amd64 image digest and the offline runner image completed a no-mount /bin/true startup check. Direct Docker inspection by tag and digest returned “No such image” despite that successful startup. Use the pinned offline Linux amd64 runner with Docker logging disabled on Mac. Trained M1 host time remains unmeasured. The prior local simulator timing implies about 9.5 seconds for 1,000 images for the simulator portion alone, excluding export, transport and reference tracing.

## Verification and minimum closure sequence

Run from the checkout with retained private data. The [audit](../scripts/week2_closeout_audit.py) reads the recorded results. The [review](../scripts/week2_validation_review.py) writes only to a fresh scratch directory. The CPU suite uses synthetic fixtures for D6 software tests. The audit prints a D5 Markdown table from the original Parquets. The local [verified output](../results/week2-closeout-20261213/verified-final.log) retains the partial cohorts.

```sh
p="$HOME/miniconda3/envs/mlenv/bin/python"
work=$(mktemp -d "$PWD/results/week2-review.XXXXXX")
export NUMBA_CACHE_DIR="$work/numba" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD/scripts"
"$p" -B scripts/week2_closeout_audit.py
"$p" -B -m unittest discover -s tests -v
PYTHONPATH="${PYTHONPATH}:$PWD/tests" "$p" -B -m unittest -v \
  test_integer test_m2_deployment test_deployment_qat test_faults test_tflm
a=results/week2-m1-d6-readiness
"$p" -B -m unittest discover -s "$a" -p test_m1_controls.py -v
"$p" -B scripts/week2_validation_review.py "$work" M2 M3 M4 M5
cp -R "$a/m1-cpu-input" "$a/initial-inventory.json" "$work/"
for lane in initial-original initial-clip10 epoch3-original
do
  "$p" -B "$a/m1_control_probe.py" "$work" "$lane"
  cmp "$work/$lane-trace.jsonl" "$a/$lane-trace.jsonl"
done
```

The first full run encountered an unwritable Numba cache. With the scratch cache **212/212 passed in 128.580 s**. An initial targeted invocation misexpanded the shell path. The corrected invocation passed **52/52 in 19.146 s** (a subset), plus **3/3 isolated controls in 4.786 s**. Logs, the additional four-step `early.py` intervention, source preflight and original progress-file copies are under `results/week2-closeout-20261213/`. The probe does not modify the live optimizer. Its copy-only interventions require the same copied inputs in a fresh directory, the readiness directory on PYTHONPATH and lane `initial-original`. All original D6 scientific fields are preserved in the [index](week2-progress-evidence.json).

1. **CPU and scientific decisions.** Address FP32 folding, decide the independent D2 requirement, validate any M4 candidate independently, and resolve the M3/M5 quality gates. The recipe reviews are complete. Further training needs a separately reviewed protocol and authorization. Derive a Week 3 GPU budget only from an agreed workload and representative backend timing.
2. **Independent GPU request.** Complete M2 Q2 seed 4 under its original settings, validate the backup and D2 proof, then recompute the full cohort. This can proceed independently of M1.
3. **Conditional M1 work.** Authorize a bounded diagnostic first. Only after stability is demonstrated, authorize fresh Q1 production, CPU median parity and then Q2 production. Keep every changed protocol separate.
4. **Final acceptance.** Reconcile 50/50 rows and ledgers in a fresh results view, regenerate the five-seed tables, check all D1–D6 gates and update D7. Obtain explicit acceptance for any deferred requirement, including unresolved resource accounting. No such deferral was assumed here.

**Feasibility.** No demonstrated path closes the original plan by executing the missing runs unchanged. Already-complete cohorts miss D5, multiple real FP32 probes fail D1, M4 misses D2 and M1 is unstable. A verified implementation repair that preserves the methodology remains possible. Otherwise closure requires an approved revision with new evidence or explicit deferrals.

## Preservation check

The repository started with unstaged and untracked work. The before/after inventory compared size, modification time and inode for 36,224 pre-existing files in the covered source, data and evidence roots, adding content hashes for source, configuration, scripts, tests and documentation. The designated progress files were backed up separately before editing. Original evidence also passed the receipt checks above. The large D6 archive was checked through its existing receipts and metadata only. Git diff whitespace checks passed and the index remained empty. No staging, commits, pushes or production changes occurred.
