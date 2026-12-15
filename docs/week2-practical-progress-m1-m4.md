# TinyFault Week 2 practical progress · M1–M4

**13 of 19 applicable requirements are operationally complete** (68.4%). This includes eight completed requirements and five accepted deviations. At the deliverable level, **4 of 7** are operationally complete. The count uses one requirement per model for D1, D2, D3 and D5, and one each for the shared D4 library, M2 D6 pilot and D7 report. The original five-model Definition of Done remains open. This matrix supersedes the earlier progress snapshot for operational decisions in the four-model scope. [Original plan](../../week2-plan.md) · [Earlier progress snapshot](week2-progress-report.md) · [Machine-readable evidence](../results/week2-practical-m1-m4/summary.json)

| Deliverable | M1 | M2 | M3 | M4 | Operational rollup |
|---|---|---|---|---|---|
| D1 · QAT and folding | COMPLETED WITH ACCEPTED DEVIATION | COMPLETED WITH ACCEPTED DEVIATION | COMPLETED WITH ACCEPTED DEVIATION | COMPLETED | COMPLETED WITH ACCEPTED DEVIATION |
| D2 · Independent float/integer agreement | INCOMPLETE | INCOMPLETE | INCOMPLETE | COMPLETED WITH ACCEPTED DEVIATION | INCOMPLETE |
| D3 · Trained median-Q1 TFLite Micro | INCOMPLETE | COMPLETED | COMPLETED | COMPLETED | INCOMPLETE |
| D4 · Shared fault library | Shared | Shared | Shared | Shared | COMPLETED |
| D5 · Production cohort and Q1 quality | INCOMPLETE | COMPLETED | INCOMPLETE | COMPLETED | INCOMPLETE |
| D6 · M2 smoke campaign | — | COMPLETED | — | — | COMPLETED |
| D7 · Shared briefing and accounting | Shared | Shared | Shared | Shared | COMPLETED WITH ACCEPTED DEVIATION |

## Accepted deviations

The D1 decision uses the previously proposed A8 screen per seed and grid, including per-machine ranking for M3. The screen requires ≤0.5 A8 step of error, ≤1 code of movement, ≥99.9% code and decision agreement, and ≤0.001 primary-metric change. M1 uses pilot A8 grids and the prior decision-level fold assessment. Strict results stay in their original records. [D1 screen and raw comparisons](week2-d1-goal-completion.md) · [Independent D2 replay](week2-d2-m1-m4-completion.md)

| Requirement | Original target | Achieved and difference | Justification and downstream scope |
|---|---|---|---|
| M1 D1 | Max FP32 error ≤1×10⁻⁵ | 1.440048×10⁻⁴, excess 1.340048×10⁻⁴. One changed argmax in 25,000. Worst seed accuracy change 0.02 percentage points. | Worst error 0.001058 A8 step on the pilot grids. Accept folding for the measured A8 workflow. A16 bias safety has a separate opt-in correction with bounded replay evidence. Production and other grid claims retain their own gates. |
| M2 D1 | Max FP32 error ≤1×10⁻⁵ | 3.051758×10⁻⁵, excess 2.051758×10⁻⁵. Zero changed argmaxes in 22,225. | Worst error 0.000117 A8 step on same-seed Q1/Q2 grids. The measured fold is sufficient for the original A8 baselines. |
| M3 D1 | Max FP32 error ≤1×10⁻⁵ | 0.02562523, excess 0.02561523. One order change in 464,625 anomaly–normal pairs. Worst seed absolute AUC change 0.000010741. | Worst error 0.075223 A8 step on same-seed grids. Accept the measured A8 anomaly-ranking workflow. Pointwise reconstruction equivalence remains a strict failure and is outside this acceptance. Reopen if a downstream objective depends on those individual coordinates. |
| M4 D2 | Agreement ≥99.9%, Macro-F1 gap ≤0.001 | Q1 seed 1 matched 1,450/1,453 (99.7935%), 0.1065 percentage points short. Macro-F1 gap 0.000680366 passes. Other nine runs strictly pass. | Three disagreements have SITTING labels. Net SITTING recall changed from 185/257 to 184/257 (0.389 percentage points). Preserve this localized difference for class-sensitive analyses. The unchanged integer reference has independent, bit-exact Q1 median parity. The modified pooling result remains supplemental. |
| D7 accounting | One-page status, GPU hours used, deviations and Week 3 impact | Current account window 3.7347 quota hours used. Pre-reset billed usage and exact charges by session are unavailable. | The scoped briefing is delivered. Keep historical console and engine durations distinct from billing. Use the conservative project charge for execution decisions. |

## Evidence retained and mandatory work

| Item | Verified state | Mandatory action and release condition |
|---|---|---|
| **M1 D5 → D3 → D2** | 0/10 frozen M1 production runs. The separately amended W8/A8 seed 0 ran 30 epochs at SGD LR 0.0001 instead of 0.01, with 89.54% validation and 88.83% previously recorded test accuracy. Its 1,000-image TFLite Micro parity is bit-identical, and its independent Mac D2 result is 4,931/5,000 (98.62%), gap 0.0014. | Complete the nine compatible amended slots once a whole authorized tranche fits. Finish the five-seed quality aggregation and strict 1,000-unit median-Q1 parity. Evaluate all new checkpoints with independent D2. Preserve the ten frozen slots and the original recipe failure separately. |
| **M2 D2** | 0/10 strict. All ten full replays yielded 98.6052%–99.2801% agreement, with maximum Top-1 gap 0.002025. Q2 seed 4 remains open at 4,390/4,445 (98.7627%) and gap 0.000225. Its small aggregate gap masks a drop from 321/350 to 316/350 correct in one class (1.43 points). | Require a validated integer-versus-float impact bound for class-sensitive or candidate-ranking use, or a genuine correction with independent evidence. Existing integer/TFLite parity remains valid. Repeating the same replay or changing the comparator earns no completion credit. |
| **M3 D2** | 0/10 strict. Window agreement 63.2422%–93.7330%, pair-order agreement 98.5832%–99.9107%, maximum AUC gap 0.005290. | Establish a comparison suitable for the downstream anomaly objective while retaining the independent float and integer references. Until there is validated evidence on ranking and reconstruction, keep D2 incomplete. Higher precision alone failed the retained tests. |
| **M3 D5 quality** | All 10 runs exist. Q1 AUC 0.808915 ± 0.005071 versus FP32 0.830460 ± 0.005344. Loss 0.021545 exceeds the 0.010000 allowance by 0.011545. All five seeds dropped and mean loss on machine 04 is 0.033830. | Review completed. The retained epoch audit checked all 100 Q1 validation events and confirmed the selected maximum for every seed. Reselecting a saved epoch cannot close the gap. Prior reduced-LR and teacher pilots missed their screens. A new validation-only candidate must justify a bounded pilot before any separate five-seed cohort. |

[D2 retained and corrected receipts](../results/week2-d2-m1-m4/per_checkpoint_metrics.csv) · [M1 production and D3 evidence](week2-m1-m4-final-closeout.md) · [Epoch and class audits](../results/week2-practical-m1-m4/summary.json)

**Production ledger.** M2, M3 and M4 have 30/40 scoped frozen runs between them. M1 adds one verified amended run. M2 and M4 pass Q1 cohort quality with losses of 0.000720 accuracy and 0.003496 Macro-F1, respectively. Their trained median-Q1 parity and M3’s remain bit-identical at intermediate and final codes. The seven D4 tests remain accepted without a waiver. The D6 archive accounts for all 60 trials, 2,700 batches and 266,700 dispositions. Its 182,245 predictions, 855 checked rejections and 83,600 other unavailable outcomes stay distinct. The estimated Week 3 M2 workload is 17.9–37.7 GPU-hours under the documented throughput assumptions. [Scoped closeout, cohorts and D6 results](week2-m1-m4-final-closeout.md) · [Fault acceptance evidence](week2-d4-technical-report.md)

**Execution gate.** The read-only Kaggle check on December 15 showed 26.2653 unreserved GPU-hours. The project cap leaves 8.3871 authorized GPU-hours. Four Q1 slots alone project to 9.4920 GPU-hours on the observed dual-T4 host. Nine slots project to 10.6785 GPU-hours even using a one-device console-time proxy. At the current project cap, the one-device budget gives 55m55s per seed for all nine. The measured interval from optimizer step 352 to 10,560 was already 61m41s for seed 0. Removing setup and artifact transfer alone cannot make the observed run fit. No new GPU workload was launched. M3’s candidate work needs a resource window that does not compete with the independent local training. The completed rows stay closed unless downstream evidence shows a material problem. [Live quota receipt](../results/week2-practical-m1-m4/quota.json) · [M1 run and budget evidence](../results/week2-m1-m4-final/m1-session-382760124/verified.json)

## Verification

The read-only reconciliation rechecked the pinned plan, D1 grid receipts, all 31 archived and fresh D2 comparisons, D3 receipts, D4 statistical gates, cohort aggregates and the static D6 totals. The M2/M4 witness audit rebuilt integer confusion counts from the archived paired changes. No training, fault runs, new inference or held-out evaluation was required. [Reconciliation script](../results/week2-practical-m1-m4/reconcile.py) · [SHA-256 inventory](../results/week2-practical-m1-m4/SHA256SUMS.txt)

```sh
d=results/week2-practical-m1-m4
scratch=$(mktemp -d /tmp/tinyfault-practical-replay.XXXXXX)
python3 -B "$d/reconcile.py" "$scratch/summary.json"
cmp "$d/summary.json" "$scratch/summary.json"
shasum -a 256 -c "$d/SHA256SUMS.txt"
```
