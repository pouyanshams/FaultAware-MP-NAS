# D1 completion review · 14 December 2026

**PARTIAL.** M4 meets the strict folding limit on all five initializers. M1, M2, M3 and M5 still fail. A versioned A16 correction resolves three previously failing M1 training cases. The new validation evidence supports a narrowly scoped A8 impact proposal for M3. It does not establish FP32 equivalence.

[Original plan](../../week2-plan.md) · SHA-256 `92dd4c33839fbd26cb8c0c8fe369dd6ccf0a3fd7245a268a968d0713951bc9b3`

[Machine-readable summary](../results/week2-d1-goal-completion/summary.json) · [25 seed rows](../results/week2-d1-goal-completion/results.csv) · [Integrity manifest](../results/week2-d1-goal-completion/SHA256SUMS.txt)

## Original requirements

| Requirement | Finding | Scope |
|---|---|---|
| Configurable QAT and `train.py --config` | Verified with limits | The original CLI completed two real M4 mixed-width updates. The separate v2 CLI completed two real M1 batches at each A16 weight width. Diagnostic runs paused deliberately. Production remains restricted to Q1/Q2. |
| Per-layer W2/W4/W8 and A4/A8/A16 | Original 37/40, amended coverage 40/40 | M1–M4 seed 0, nine uniform pairs and one mixed assignment each. Original M1 W2/W4/W8 with A16 failed. Only those three cells use v2 for this count. M5 coverage is historical. |
| Initialization, forward, backward and optimizer | Verified on short runs | Each matrix case used the matching FP32 initializer, two committed updates and a separate replay of update two. Loss and gradients had to be finite and weights had to change. |
| STE, clipping, observers and bias | PASS in regressions, opt-in A16 amendment | Identity gradients, per-channel 100-point MSE search, clipping refresh, 0.99 EMA, frozen evaluation, asymmetric A4/A8, symmetric A16, signed int32 bias and overflow rejection. |
| Save and recover model, optimizer and quantization state | PASS in tested cases | Exact replay includes quantizer buffers and metadata. Four disk checkpoints independently matched the model, optimizer, scheduler, sampler, loader RNG and global RNG, plus both logged losses. |
| Fold BatchNorm into weights and biases | PASS | Native affine parameters and identity replacements. The archived audit covers 170 pairs. No post-affine operation qualifies. |
| Maximum absolute FP32 error ≤ 1e-5 | **FAIL, 5/25 seeds** | Original unfused outputs, original batches and all retained probes. Only M4 passes. |
| Downstream compatibility | Bounded evidence | Eight unchanged W4/A8 and W8/A8 controls across M1–M4. Fifteen A16 M1 integer smoke checks passed the simulator's clean-range checks. No TFLM or general A16 claim. |

[Original training code](../src/tinyfault/qat/) · [CLI receipt](../results/week2-d1-goal-completion/cli-v1.json) · [Independent replay](../results/week2-d1-goal-completion/independent-cli.json) · [Regression log](../results/week2-d1-goal-completion/regression.log) · [Historical pair audit](week2-d1-technical-report.md)

## Folding and practical impact

Maxima include validation and the retained probes. Means, relative errors and decisions cover validation only. The previous and current maxima coincide because every new reduction failed its screening test. No production fold was replaced.

| Model | Previous max | Latest max | Mean absolute | Max relative | Strict | Validation changes | Mean metric change |
|---|---:|---:|---:|---:|---|---:|---:|
| M1 | 1.440048e-4 | 1.440048e-4 | 1.057237e-5 | 0.3244 | FAIL | 1 / 25,000 | +0.004 percentage points |
| M2 | 3.051758e-5 | 3.051758e-5 | 1.832978e-6 | 1.2663 | FAIL | 0 / 22,225 | 0 |
| M3 | 2.562523e-2 | 2.562523e-2 | 1.430028e-5 | 63.325 | FAIL | 1 / 464,625 pairs | −0.00000214823 AUC |
| M4 | 4.768372e-6 | 4.768372e-6 | 4.532565e-7 | 0.00634 | PASS | 0 / 7,265 | 0 |
| M5 | 5.722046e-5 | 5.722046e-5 | 2.817371e-6 | 0.1517 | FAIL | 0 / 48,545 | 0 |

M1 changed [one borderline decision](../results/week2-d1-local-20261214/m1-decision.json). M2's zero accuracy change follows from identical argmax labels. M5's validation maximum was 2.348423e-5 and the synthetic probe set its overall maximum. Relative error uses max(|reference|, 1e-12) as the denominator, so values near zero can dominate. [Previous results](week2-d1-local-remediation-20261214.md) · [Verified inputs](../results/week2-d1-goal-completion/inputs.json) · [Per-seed comparisons](../results/week2-d1-goal-completion/results.csv)

### Why M3 still fails

At the seed-2 witness, folding the first linear pair alone changed the final coordinate by −0.0260639. Rounding the ideal first pair once and leaving the suffix untouched still shifted it by −0.00872087. The reference rounds its dot product before normalization. Redistributing the scale changes the rounding sequence and the downstream layers amplify it. [Arithmetic separation](../results/week2-d1-local-20261214/isolation.json)

| New M3 method | Largest error on five archived worst batches | Outcome |
|---|---:|---|
| Ascending column energy | 0.00921202 | Reject |
| Compensated sum of 16-column blocks | 0.02170134 | Reject |
| Fixed −64 input origin, adjusted first bias | 0.02778196 | Reject |
| High and residual weight parts, two FP32 dots | 0.01434612 | Reject |
| FP64 dot and bias, one FP32 rounding per folded pair | 0.02038002 | Reject |

These are lower bounds on full-validation maxima. No coefficients were fitted to examples. The best screened result still exceeds the limit by over 921 times. The independent scalar counterexample has two distinct original weights with identical rounded folded parameters. At input 598 their unfused outputs differ by 0.0001220703125. Any function of that input and those stored parameters alone must miss at least one by 0.00006103515625. This rules out a universal guarantee with that representation. It does not prove that every possible implementation fails on this finite corpus. [Algorithms](../results/week2-d1-goal-completion/fold_search_v1.py) · [Counterexample, pair traces and failed candidates](../results/week2-d1-goal-completion/reductions-v1.json)

### Proposed A8 impact screen, version 1

Use the resolution of the intended A8 output grid and the original plan's independent 99.9% agreement and 0.1-point metric budgets as operational checks. The proposal requires every absolute perturbation to fit within half an A8 step, the maximum rounding error of an unsaturated nearest-code quantizer. Also require no jump larger than one code, ≥99.9% code and decision agreement, and absolute metric change ≤0.001 in unit-scale metrics. Apply this separately to every seed and both grids, and check M3 rankings separately per machine. These criteria were assessed retrospectively. They do not alter D1 or D2.

| Model | Validation outputs | Errors >1e-5 | Worst seed ‖error‖₂ / ‖reference‖₂ | Changed Q1 / Q2 output codes | Max error in A8 steps | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| M1 | 250,000 | 109,222 | 2.526e-6 | 11 / 20 | 0.001058 | Meets screen on pilot grids only |
| M2 | 266,700 | 1,684 | 2.707e-7 | 3 / 1 | 0.000117 | Proposed deviation |
| M3 | 1,339,328,000 | 537,362,970 | 3.119e-6 | 54,982 / 55,918 | 0.075223 | Proposed deviation for A8 anomaly ranking only |
| M4 | 43,590 | 0 | 1.514e-7 | 0 / 0 | 0.000042 | Strict control |
| M5 | 242,725 | 3,368 | — | — | — | Prior decision-level deviation retained, new screen deferred |

Each code count uses the full output denominator separately. Both FP32 outputs were projected onto the **same fixed grid** derived from a verified checkpoint. This measures sensitivity to folding, without comparing QAT inference with integer inference. M2–M4 use same-seed Q1/Q2 checkpoints. M1 uses the two seed-0 epoch-3 learning-rate pilots as proxies across seeds. Independent NumPy encoding matched the project encoder on the first batch for each grid. No observed code moved by more than one.

M3's original and folded output RMS values were 30.46331937 and 30.46331910. Of 1,339,328,000 coordinates, 15,815,242 exceeded 1e-4, 735,656 exceeded 1e-3 and 1,165 exceeded 1e-2. The largest clip MSE change was 3.21753e-5 over 6,155 clips. The [seed-4 machine-04 inversion](../results/week2-d1-goal-completion/impact-M3-4.json) affected one of 23,275 pairs there, with no tied pairs. The two filenames beginning with `test/` belong to the frozen validation manifest. No held-out evaluation ran. The evidence supports ranking use only. Pointwise reconstruction remains outside tolerance.

[Impact implementation](../results/week2-d1-goal-completion/impact_v1.py) · [Decision rules](../results/week2-d1-goal-completion/acceptance_v1.py) · [Full distributions and checkpoint identities](../results/week2-d1-goal-completion/summary.json) · [M1 pilot Q1](../results/week2-amendments-20261214/M1-Q1-lr-v1-s0b/receipt.json) · [M1 pilot Q2](../results/week2-amendments-20261214/M1-Q2-lr-v1-s0/receipt.json)

## A16 training correction

M1 seed 0, stem channel 8, had folded bias −0.907888. The original first batch needed bias-code magnitudes of 2.83e9, 1.41e10 and 2.56e11 at W2, W4 and W8, respectively. All exceeded signed int32. The original error is retained in [M1 recovery evidence](../results/week2-d1-goal-completion/recovery-M1.json).

**d1-a16-bias-guard-v2** keeps the original MSE-selected scale and grid index as nominal state. For A16 inputs it raises only an unsafe effective channel scale enough to reserve int32 room for the bias and centered dot product. With fan-in F and weight code bound Q, the conservative bias budget is 2³¹−1−32767×F×Q. For a nonpositive budget the implementation bounds the dot with the weight L1 norm and half a code of rounding per term. The floor rounds upward to FP32. The observer, STE, stored weights, bias, optimizer, learning rate and FP32 fold are unchanged. Effective weight codes can change. Versioned state prevents accidental loading as a legacy checkpoint.

| Diagnostic | Result |
|---|---|
| [M1 A16 verification](../results/week2-d1-goal-completion/confirmation-v2.json) | 15/15 exact second-step replays across five FP32 initializers × three weight widths using the same fixed minibatches. Nine cases changed at least one scale. |
| Real M1 CLI checkpoints | Two batches of 128 per width. [W2](../results/week2-d1-goal-completion/cli-v2-w2a16/receipt.json) · [W4](../results/week2-d1-goal-completion/cli-v2-w4a16/receipt.json) · [W8](../results/week2-d1-goal-completion/cli-v2-w8a16/receipt.json) |
| [M2](../results/week2-d1-goal-completion/recovery-M2.json) | Ten exact replays with the trained FP32 initializer and synthetic inputs. Local training audio at `../tinyfault-datasets/speech_commands_v0.02/` was unavailable. The verified validation MFCC cache was used only for validation. |
| [M3](../results/week2-d1-goal-completion/recovery-M3.json) and [M4](../results/week2-d1-goal-completion/recovery-M4.json) | Ten exact replays each on frozen training samples. The original M4 CLI also completed two batches of 64. |
| [Prior M5 evidence](../results/week2-d1-local-20261214/regression-final.log) | Existing graph checks and ten archived Q1/Q2 runs retained. No fresh M5 training, code-grid study or full width/recovery matrix. |

The opt-in [implementation](../results/week2-d1-goal-completion/bias_guard_v2.py) and [diagnostic CLI](../results/week2-d1-goal-completion/v2/train.py) live outside the frozen source tree. No production recipe or existing checkpoint changed. This does not resolve the [historical M1 Q1 instability and shift-56 failure](week2-technical-closeout-20261214.md). The diagnostic uses the original M1 SGD rate 0.01. No long-run stability or production credit is implied.

**M5 quality improvement — DEFERRED — WEAK FP32 BASELINE.** The [archived five-seed results](../results/week2-remediation-20261214/final/evidence.json) give FP32 macro-F1 0.365619, Q1 0.351010 and Q2 0.346313. Q1's loss of 0.014609 exceeds the original 0.01 limit. Q2 is report-only. The M5 D1 strict failure and historical D2 failures remain open.

## Verification and scope

The [47 passing CPU tests](../results/week2-d1-goal-completion/regression.log) include 11 [new regressions](../results/week2-d1-goal-completion/test_goal_v2.py) and 36 prior tests. Three older tests that execute M5 graphs were reused from the prior 39-test log. The 25 FP32 identities, 134 pinned inputs and original 65 probe comparisons were reconciled. One validation pass per M1–M4 seed supplied the new output distributions and code counts. The M5 numbers come from retained evidence.

Apple Silicon CPU, one thread per numerical worker, at most two concurrent numerical jobs, CUDA and MPS disabled. Peak sampled worker high-water RSS was 1.06 GiB, with at least 3.05 GiB sampled available. The first import selected the repository CPU environment probe. The subsequent path-qualified preflight verified the actual inputs. The first recovery run stopped at the original M1 bias overflow, then the diagnostic recorded every failing combination. PyArrow's cache-size queries were unavailable in the sandbox. The independent tensor and checkpoint checks passed.

From the repository root, verify with `shasum -a 256 -c results/week2-d1-goal-completion/SHA256SUMS.txt`. The manifest covers the report, scripts, tests, receipts, diagnostic checkpoints and result files, excluding itself and transient Numba caches. The results directory is Git-ignored. No GPU work, production submissions, D2–D7 remediation, staging, commits or pushes occurred.

To reproduce the regression suite in a fresh log with the local Python 3.12.12 and PyTorch 2.10.0 environment, run the following from the repository root.

```sh
d=results/week2-d1-goal-completion
env CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONDONTWRITEBYTECODE=1 \
  NUMBA_CACHE_DIR="$PWD/$d/numba" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  NUMBA_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  PYTHONPATH="$d:src:results/week2-d1-folding-resolution:results/week2-d1-local-20261214:scripts:tests" \
  "$HOME/miniconda3/envs/mlenv/bin/python" -B "$d/regression_v2.py" regression-replay.log
```
