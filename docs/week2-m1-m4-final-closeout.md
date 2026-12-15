# TinyFault Week 2 technical closeout · M1–M4

## Weekly briefing · 15 December 2026

**Strict scoped completion remains open.** There are **30/40 completed frozen QAT runs** and **one separately verified M1 Q1 amendment**, for **31/40 covered slots including the amendment**. M2 and M4 meet the five-seed Q1 quality requirement. M3 misses it. This report covers four models. The authoritative plan requires five. [Original plan](../../week2-plan.md) · [Machine-readable evidence](../results/week2-m1-m4-final/summary.json) · [Per-seed metrics](../results/week2-m1-m4-final/metrics.csv)

| Deliverable | M1 CIFAR-10 | M2 Speech Commands V2 | M3 ToyADMOS | M4 UCI HAR |
|---|---|---|---|---|
| D1 folding and QAT | **FAIL** · folding, isolated A16 correction verified | **FAIL** · folding | **FAIL** · pointwise folding | **PASS** · folding and width controls |
| D2 float-QAT agreement | **FAIL** · amended Q1 seed 0 | **FAIL** · 0/10 strict | **FAIL** · 0/10 strict | **FAIL** · 9/10 strict |
| D3 trained median TFLM | **BLOCKED** · single trained seed passes, median unavailable | **PASS** · seed 1 | **PASS** · seed 0 | **PASS** · seed 4 |
| D4 fault library | **PASS** · shared library | **PASS** · shared library | **PASS** · shared library | **PASS** · shared library |
| D5 cohort and quality | **BLOCKED** · 0/10 frozen, 1 amended | **PASS** · 10/10 | **FAIL** · 10/10, Q1 quality | **PASS** · 10/10 |
| D6 pilot | Outside pilot scope | **PASS** · 60 trials and sizing estimate | Outside pilot scope | Outside pilot scope |
| D7 reporting | Delivered | Delivered | Delivered | Delivered |
| Week 3 readiness | Hold for cohort, strict D2 and median parity | D3 and Q1 quality ready. Resolve strict D1/D2 disposition before sign-off. | Hold for Q1 quality and original D1/D2 | D3 and Q1 quality ready. Resolve strict D2 disposition before sign-off. |

This continuation launched **zero GPU jobs**. Kaggle reported **3.7347 quota hours used** in the current window and **26.2653 hours available**. The remaining conservative project allowance is **8.3871 GPU-hours**. Historical pre-reset billing and exact session charges remain unavailable. VWW and the independent D6 collector were outside the execution scope. [GPU accounting and M1 receipt](../results/week2-m1-m4-final/m1-session-382760124/verified.json)

## D1 · Folding and configurable quantization

| Model | Maximum absolute error | Mean absolute validation error | Strict threshold | Practical validation evidence |
|---|---:|---:|---:|---|
| M1 | 1.44005×10⁻⁴ | 1.05724×10⁻⁵ | 1×10⁻⁵ | One decision changed out of 25,000. A8 screen used seed-0 pilot grids. |
| M2 | 3.05176×10⁻⁵ | 1.83298×10⁻⁶ | 1×10⁻⁵ | Zero decisions changed out of 22,225. |
| M3 | 2.56252×10⁻² | 1.43003×10⁻⁵ | 1×10⁻⁵ | One of 464,625 anomaly–normal pairs changed ordering. Material pointwise error remains. |
| M4 | 4.76837×10⁻⁶ | 4.53257×10⁻⁷ | 1×10⁻⁵ | Zero decisions changed out of 7,265. |

The original path passed 37/40 scoped width and mixed-width control cases. The opt-in A16 bias guard raises an unsafe effective per-channel scale to reserve int32 room for folded bias and accumulation. It recovered three M1 A16 cases in short replays. In FP32, folding changes when the dot product and normalization round. M3 amplifies the first folded pair’s error and still exceeds tolerance under each screened coefficient and reduction method. Practical A8 effects remain separate from strict compliance. [D1 numerical and replay evidence](week2-d1-goal-completion.md)

## D2 and D3 · Float agreement and independent integer parity

| Model | Strict Q1 / Q2 | Independent integer evidence |
|---|---|---|
| M1 | Frozen production unavailable. Amended Q1 seed 0 matched 4,932/5,000 (98.64%), with a 0.14-point absolute gap. Both strict gates failed. | Newly verified 1,000-image TFLM comparison on the trained amended checkpoint. All intermediate and final codes and 14 fixed-point parameter frames matched. |
| M2 | 0/5 · 0/5 | Trained Q1 median seed 1 matched all codes across 1,000 examples. Independent arithmetic matched the simulator for Q1 seed 1 and Q2 seed 4. |
| M3 | 0/5 · 0/5 | Trained Q1 median seed 0 matched all codes across 1,000 clips and 340,000 windows. The archived float comparison checks rankings and reconstruction-window agreement. |
| M4 | 4/5 · 5/5 | Trained Q1 median seed 4 matched all codes across 1,000 windows. Independent arithmetic matched the simulator for Q1 seed 1. |

Strict D2 requires ≥99.9% agreement and ≤0.1 percentage point metric difference (≤0.001 AUC for M3). The retained original comparisons pass **9/30** for completed frozen runs. The deployment-aware replays share arithmetic with the integer simulator and are supplemental. The M1 seed-0 TFLM comparison independently verifies the deployed codes of the amended checkpoint. Trained median acceptance requires all five compatible Q1 results. [Original and supplemental numerical analysis](week2-technical-closeout-20261214.md) · [M1 TFLM receipt](../results/week2-m1-m4-final/m1-amended-seed0-d3/parity.json)

- **M1 amended Q1 seed 0.** On 256 prespecified validation images, the independent stem convolution and Q31 implementation matched all 4,194,304 simulator stem codes. Float QAT differed at 2,708 stem codes, of which the direct-versus-double-rounding comparison explains 2,705. Two decisions differed. Individual boundary substitutions first changed them at global pooling and the stage-2 projection shortcut, respectively. This localizes mechanisms on the subset. The full 5,000-image D2 failure stands. [M1 witness](../results/week2-m1-m4-final/m1-seed0-d2-witness.json)
- **M2 Q2 seed 4 remains OPEN / FAIL.** The original result is 4,390/4,445 (98.7627%) with a 0.02250-point Top-1 gap. The integer witness identifies Q31 double rounding and pooling on an input lattice. The signed-mean probe fell to 4,376/4,445.
- **M4 Q1 seed 1 remains strict FAIL.** Original agreement was 1,450/1,453 (99.7935%) and the macro-F1 gap was 0.06804 points. The existing practical deviation applies to validation impact. The signed-mean intervention gave 1,452/1,453. It clears the numeric agreement threshold with a modified comparator. The independent arithmetic witness localized the three original decision flips to the mean-pool boundary.

[M2 seed-4 witness](../results/week2-remediation-20261214/M2-Q2-4.json) · [M4 seed-1 witness](../results/week2-remediation-20261214/M4-Q1-1.json)

## D5 · Validation and held-out results

Figures are unit-scale mean ± sample SD across the five original seeds. M1 and M2 use Top-1 accuracy, M3 mean machine ROC-AUC, and M4 macro-F1. Historical held-out results were read from receipts.

| Model | Profile | Validation mean ± SD | Test mean ± SD | Validation delta vs FP32 |
|---|---|---:|---:|---:|
| M1 | FP32 | 0.894560 ± 0.003573 | 0.888900 ± 0.002643 | — |
| M1 | Q1 / Q2 frozen | — | — | — |
| M2 | FP32 | 0.933948 ± 0.001086 | 0.927280 ± 0.009445 | — |
| M2 | Q1 | 0.933228 ± 0.001671 | 0.923599 ± 0.006516 | −0.000720 |
| M2 | Q2 | 0.916130 ± 0.006852 | 0.905521 ± 0.011920 | −0.017818 |
| M3 | FP32 | 0.830460 ± 0.005344 | 0.809476 ± 0.006545 | — |
| M3 | Q1 | 0.808915 ± 0.005071 | 0.784890 ± 0.002705 | −0.021545 |
| M3 | Q2 | 0.810713 ± 0.044301 | 0.790390 ± 0.047061 | −0.019746 |
| M4 | FP32 | 0.966584 ± 0.007544 | 0.932170 ± 0.008668 | — |
| M4 | Q1 | 0.963088 ± 0.014899 | 0.933908 ± 0.004304 | −0.003496 |
| M4 | Q2 | 0.965363 ± 0.006684 | 0.930714 ± 0.003451 | −0.001220 |

**M1 amended Q1 seed 0.** Session 382760124, notebook 152108539 version 1, produced all 30 epochs and 10,560 optimizer steps. Q1 retained W8/A8, batch 128, momentum 0.9 and cosine decay, with initial SGD LR changed from 0.01 to 0.0001. The 89.54% best integer validation accuracy was at epoch 18. The once-only test ledger reports 88.83%. The original shift-56 error and original partial run retain their failure status. The amended Q2 LR trial reached 85.62% validation at epoch 3 and remains a pilot.

The Mac ZIP matched all **29** listed files. The producer’s manifest matched **28** files and the backup matched **14** members byte for byte. Best checkpoint SHA-256 `454f148d2bbbd17d2f9410591200a532edccc6185f6774dbda95f8f5dd785c12`. Last checkpoint SHA-256 `841fe8674b57aee366f1322bd60828e78f137653bcf4345c10e898a9471779d2`. Backup SHA-256 `6fea8d4094c8b80a9b9f3cfc09803d70f4495fd212803a6d1173dfd89600b423`. [Verification receipt](../results/week2-m1-m4-final/m1-session-382760124/verified.json) · [Amendment protocol](../results/week2-amendments-20261214/protocol.md)

**M3 quality.** An independent pair counter recomputed all 20 machine AUCs for five Q1 seeds from retained integer clip scores and the frozen validation manifest. All five seeds lost AUC against paired FP32. Average loss by machine was 0.014095, 0.008945, 0.029310 and 0.033830 for IDs 01–04. The original float-QAT mean is 0.808876, so the quality loss already appears in the trained float-QAT path. The reduced-LR and FP32-teacher seed-3 pilots reached 0.787995 and 0.751755 after one epoch. The paired seed-3 FP32 score was 0.837286 and the original selected Q1 reached 0.804822. Both amendments missed their validation screen. The Q2 seed-4 paired drop of 0.094990 triggers the plan’s review flag. [Scoped independent analysis](../results/week2-m1-m4-final/summary.json)

## D4, D6 and GPU accounting

All **49 targeted CPU regressions** passed. The D4 statistical rerun tested 1.6 million eligible bits per mode at BER 0.001. P-values were 0.93024, 0.52359, 0.01327 and 0.72619 for FM2–FM5. Historical acceptance also covers the all-graph zero-fault check, mask repeatability, stuck values, burst lengths, accumulator shortcut and placement after requantization and fused ReLU. [CPU run log](../results/week2-m1-m4-final/cpu-scoped.log) · [D4 acceptance report](week2-d4-technical-report.md)

| D6 mode | BER | Correct / predicted | Unavailable / 44,450 | Conditional accuracy | Available and correct | Scheduled/s during timed batches |
|---|---:|---:|---:|---:|---:|---:|
| FM2 | 1×10⁻⁵ | 41,325 / 44,450 | 0 | 92.9696% | 92.9696% | 26.78 |
| FM2 | 1×10⁻⁴ | 39,505 / 44,450 | 0 | 88.8751% | 88.8751% | 26.05 |
| FM2 | 1×10⁻³ | 19,070 / 44,450 | 0 | 42.9021% | 42.9021% | 12.15 |
| FM3 | 1×10⁻⁵ | 33,528 / 40,005 | 4,445 | 83.8095% | 75.4286% | 41.82 |
| FM3 | 1×10⁻⁴ | 4,630 / 8,890 | 35,560 | 52.0810% | 10.4162% | 54.75 |
| FM3 | 1×10⁻³ | 0 / 0 | 44,450 | Undefined | 0% | 73.83 |

The M2 Q1 seed-1 clean baseline was **93.2958%**. The archived CPU pilot finalized 60 trials and 2,700 batches. Its 266,700 outcomes contain 182,245 predictions, 855 checked-arithmetic rejections and 83,600 other unavailable outcomes from aborted batches. End-to-end throughput is **15.21 scheduled** and **10.39 predicted** examples/s over 17,537.776 s. As prediction availability falls, attempted/s measures rejection and abort handling too. Week 3 sizing for 1,333,500 scheduled M2 validation inputs is **17.9–37.7 GPU-hours** under the existing 0.5×–2× CPU timed-batch throughput proxy, with the recorded overhead held fixed. The 72.3-hour stress scenario assumes full attempts and the slower rate. These are extrapolations. [Independent archive reconciliation](../results/week2-d6-production-20261213/direct-retention/independent-reconciliation.json) · [Sizing assumptions](week2-technical-closeout-20261214.md)

Kaggle M1 seed 0 reported **4,036.802 engine seconds** and **4,271.400 console seconds**. Two physical Tesla T4s were allocated and one visible to PyTorch. The current-window account increased by **9,406.354 seconds** since the submission baseline, with possible separate interactive use. Charging the full increase against the 11-hour allowance leaves **30,193.646 seconds**. Four Q1 slots alone project to **34,171.202 GPU-seconds** at the observed dual-T4 allocation and console pace. Nine slots project to **38,442.603 GPU-seconds** even at the one-device console proxy. The budget cannot release the outstanding cohort at the observed pace. The seed-4 M2 receipts separately verify 4,038.409 quota seconds across its first attempt and resume. Those seconds are already part of the current-window account value.

## Reproduction and outstanding work

Use the existing M2–M4 D3 receipts while their median training cohorts remain identical. M1 median D3 requires five completed Q1 rows of compatible source, recipe and environment before running the production selector. M3 requires a validation-supported candidate that limits loss in anomaly rankings. The M1 budget gate, the comparator and folding thresholds, and the M3 quality threshold remain in force.

From the repository root, recompute the evidence into a fresh output directory and verify the delivered artifacts.

    cd "$HOME/Desktop/tinyfault"
    py="$HOME/miniconda3/envs/mlenv/bin/python"
    out=$(mktemp -d /tmp/tinyfault-m1-m4-reconcile.XXXXXX)
    env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" -B results/week2-m1-m4-final/reconcile.py "$out"
    shasum -a 256 -c results/week2-m1-m4-final/SHA256SUMS.txt

For an independent replay of the recovered M1 checkpoint checks, the bounded float-versus-integer witness, or the provisional seed-0 reference comparison, use new paths. The parity command needs Docker with the pinned Debian image and the existing audited TFLM runner.

    export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
    export NUMBA_CACHE_DIR="$out/numba"
    mkdir "$NUMBA_CACHE_DIR"
    "$py" -B results/week2-m1-m4-final/verify_m1_seed0.py --output "$out/verified-m1.json"
    "$py" -B results/week2-m1-m4-final/m1_d2_witness.py --output "$out/m1-witness.json"
    "$py" -B results/week2-m1-m4-final/m1_seed0_parity.py --output-dir "$out/m1-tflm"

[M1 recovery verifier](../results/week2-m1-m4-final/verify_m1_seed0.py) · [CPU TFLM seed-0 verifier](../results/week2-m1-m4-final/m1_seed0_parity.py) · [Production median command](week2-d3-technical-report.md#reproduction) · [Integrity manifest](../results/week2-m1-m4-final/SHA256SUMS.txt)
