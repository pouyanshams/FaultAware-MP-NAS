# TinyFault Week 2 D2 · M1–M4

## Strict acceptance

**Global D2 remains incomplete.** The original acceptance criteria require at least 99.9% agreement and an absolute primary-metric difference at most 0.001 across the complete frozen validation split. For M3, a reconstruction window agrees only if every coordinate is within one output code. The tie-aware anomaly–normal pair ordering is averaged across four machines, and both agreements must reach 99.9%. No thresholds, validation IDs, labels, checkpoints, or independent inference arithmetic changed. [Original plan](../../week2-plan.md) · [Per-checkpoint metrics](../results/week2-d2-m1-m4/per_checkpoint_metrics.csv) · [Machine-readable evidence](../results/week2-d2-m1-m4/summary.json)

| Model | Full validation per checkpoint | Frozen Q1 | Frozen Q2 | Additional evidence | Strict status |
|---|---|---:|---:|---|---|
| M1 | 5,000 images | 0/5 eligible | 0/5 eligible | Amended Q1 seed 0 · 4,932/5,000 archived, 4,931/5,000 on Mac CPU, gap 0.0014 in both | **FAIL** for the amended checkpoint. **BLOCKED** for the frozen cohort. |
| M2 | 4,445 utterances | 0/5 pass | 0/5 pass | Q2 seed 4 remains open at 4,390/4,445 (98.7627%) with a 0.000225 Top-1 gap | **FAIL** |
| M3 | 1,231 clips, 418,540 windows | 0/5 pass | 0/5 pass | All 10 original reconstruction results miss 99.9%. Some also miss the ranking or AUC gate. | **FAIL** |
| M4 | 1,453 windows | 4/5 pass | 5/5 pass | Q1 seed 1 stays at 1,450/1,453 (99.7935%), gap 0.000680366 | **FAIL** |

Across **31 available checkpoints**, the strict result is **9 PASS, 22 FAIL**. The **40 original slots** comprise **9 PASS, 21 FAIL and 10 BLOCKED**. All 10 blocked positions lack an eligible frozen M1 checkpoint. Counting the separate amended Q1 result, nine positions lack any complete checkpoint. The historical M1 Q2 pilot remains ineligible. A supplemental deployment-aware result is separate evidence and earns no strict credit.

All 31 available checkpoints were rerun on their complete frozen validation selections. No strict status changed. The Mac CPU measurements reproduced the archived figures for 29 checkpoints. Two changed by one matching prediction each. The immutable checkpoints, preprocessing fingerprints, quantization fingerprints and split fingerprints were verified in all 31 comparisons.

| Archive versus Mac CPU replay | Archived matches | Mac CPU matches | Archived gap | Mac CPU gap | Status |
|---|---:|---:|---:|---:|---|
| Amended M1 Q1 seed 0 | 4,932/5,000 (98.64%) | 4,931/5,000 (98.62%) | 0.0014 | 0.0014 | **FAIL** in both |
| M2 Q2 seed 3 | 4,389/4,445 (98.7402%) | 4,390/4,445 (98.7627%) | 0.001349831 | 0.001574803 | **FAIL** in both |

Replaying both checkpoints with the original acceptance module on the same Mac exactly reproduced the isolated snapshot's matching prediction counts, float metrics, integer metrics and strict statuses. This rules out the patch as the source of the two differences. The archived receipts lack the paired per-example predictions needed to locate the changes relative to the Mac run. [M1 same-Mac control](../results/week2-d2-m1-m4/legacy-replays/M1-Q1-0-amended.json) · [M2 same-Mac control](../results/week2-d2-m1-m4/legacy-replays/M2-Q2-3.json)

## What changed

The isolated source snapshot changes only the D2 acceptance module. It rejects a deployment-aware forward as the strict comparator. The earlier API could accept such a model and return a strict pass using shared deployment arithmetic. This is now covered by a synthetic negative control. [Versioned source snapshot](../results/week2-d2-m1-m4/worktree-v1/) · [Reviewable patch](../results/week2-d2-m1-m4/d2-independent-exact-v1.patch)

The gate now derives agreement and metric differences from exact counts. Accuracy and macro-F1 use confusion counts. M3 uses matching-window counts and tie-aware pair counts for rank agreement and AUC. The public metrics retain their original numerical definitions and display precision. A classifier test with 999/1,000 matches and an exactly 0.001 metric gap now passes even though subtracting the binary64 display values gives 0.0010000000000000009. A case over either limit still fails. [Isolated validation module](../results/week2-d2-m1-m4/worktree-v1/src/tinyfault/integer/validation.py) · [Regression tests](../results/week2-d2-m1-m4/test_strict_gate.py)

## Numerical investigation

The precision-only candidate runs a separate float-QAT graph in binary64, lifting the original stored weights, scales and bias codes exactly and continuing to use real single-round fake quantization. It does not use outputs or arithmetic from the integer simulator. The same-input arithmetic probe independently reconstructs per-channel weights and folded bias codes, proves the sampled accumulator bounds, and separately evaluates Q31 multiplication, both rounding stages, zero points, saturation, fused ReLU, residual rescaling and pooling. The first stored-code change is tracked independently from an output decision change. [Numerical probes](../results/week2-d2-m1-m4/diagnose.py) · [Independent arithmetic](../results/week2-d2-m1-m4/numerical_oracle.py) · [Operator distributions](../results/week2-d2-m1-m4/operator_diagnostics.csv)

| Case | Early divergent boundary | FP32 / FP64 observed disagreements | Full-split allowance | FP64 upper bound on full agreement |
|---|---|---:|---:|---:|
| M1 amended Q1 seed 0 | Stem convolution `stem.0` on 1,536/1,536 examined images | 13 / 13 of 1,536 predictions | 5 | 99.7400% |
| M2 Q1 seed 1 | First convolution `0.0` on 1,000/1,000 examined examples | 6 / 6 of 1,000 predictions | 4 | 99.8650% |
| M2 Q2 seed 4 | First convolution `0.0` on 512/512 examined examples | 8 / 8 of 512 predictions | 4 | 99.8200% |
| M3 Q1 seed 3 | First differences are distributed across affine layers, with layer `3` most frequent at 2,578/10,880 FP32 windows | 1,966 / 1,966 of 10,880 windows | 418 | 99.5303% |
| M3 Q2 seed 4 | Layer 3 first on 6,837/10,880 FP32 windows | 4,071 / 4,071 of 10,880 windows | 418 | 99.0273% |
| M4 Q1 seed 1 | First convolution `0.0` on all 67 examined windows | 3 / 3 of 67 predictions | 1 | 99.7935% |

The upper bounds assume every unexamined sample agrees. M4’s diagnostic includes the three previously identified disagreement IDs, so its subset rate is unsuitable as an unbiased estimate of full-split accuracy. The combined M1 subsets are disjoint. The remaining M4 Q2 control preserved every sampled decision despite differences in stored codes.

| Prior supplemental comparison | Result | Strict interpretation |
|---|---:|---|
| M2 Q2 seed 4 deployment-compatible forward | 4,445/4,445 | Shares reference deployment semantics. The independent strict comparison still fails. [Separate receipt](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/validation-verification.json) |
| M4 Q1 seed 1 signed-mean intervention | 1,452/1,453 | Passes the numeric gate with a modified comparator. Two of the three mismatches change, with the original macro-F1 gap retained. [Intervention receipt](../results/week2-remediation-20261214/M4-Q1-1.json) |

On identical stored inputs, the independent oracle matched every checked simulator code across the seven representative checkpoints. For M1 Q1, the initial eight-image same-input probe found 1,269 local float-versus-deployment code differences, with 1,267 absent under real single rounding. Its three residual additions had zero local differences in that prefix, and integer global average pooling contributed 442. For M2 Q2 seed 4, 21,792 of 21,794 local differences were absent under real single rounding. For M4 Q1 seed 1, global average pooling accounted for 224 of 400 local code differences in the same-input probe. The effect includes rounding on the signed **input** lattice before output requantization. The earlier prefix-replacement witness locates the decision changes at that boundary for `subject/21/train/4013`, `subject/21/train/4021` and `subject/28/train/6492`. [M4 witness receipt](../results/week2-d2-m1-m4/probe/M4-Q1-1.json)

An exact accumulator of 3 with a scale ratio of 1/8 illustrates the irreducible operator difference. Direct real rounding of 3/8 gives 0. The TFLM path first rounds 3×1/2 to 2, then rounds 2/4 to 1. This disagreement persists in exact arithmetic. A negative example is accumulator −13 at ratio 3/16, where real rounding gives −2 and TFLM gives −3. At a pool boundary with signed input codes 0 and 1 and a scale ratio of 1/2, real averaging and output rounding give 0. The TFLM input-lattice mean first rounds to 1, and requantization gives 1.

These are concrete blockers for using higher precision alone while preserving the original real-domain comparator, checkpoint codes, and reference integer outputs. The probes did not find an operator defect that could remove these differences without changing the specified behavior. A training change would need to make predictions robust to the difference between the two legitimate arithmetic contracts. The current evidence cannot establish that such a change would meet D2. No retraining was authorized or launched.

## Regression protection and reproduction

Historical receipts stay intact. The tested implementation uses a copied source tree, with the original integer graph, arithmetic, quantizers, fault code, exporter and checkpoint loaders preserved byte-for-byte. The four fresh TFLite models are byte-identical to their archived exports. The pinned TFLite Micro runner also matched fresh intermediate codes, final outputs and prepared parameters on four inferences per model. The archived 1,000-unit checks remain in force, including 340,000 inference windows across 1,000 M3 clips. M1 parity covers the amended Q1 seed 0 checkpoint. [TFLite Micro parity evidence](../results/week2-d2-m1-m4/tflm/parity.json) · [Regressions](../results/week2-d2-m1-m4/regression.log) · [SHA-256 inventory](../results/week2-d2-m1-m4/SHA256SUMS.txt)

All 42 scoped CPU regression tests passed, including original D2 rounding and saturation, D4 fault semantics, Q1/Q2 width identity, and TFLite parity fixtures. Both new acceptance defect controls failed as expected against the historical module. Full replays used serial background QoS and one CPU thread. macOS reported 61% system-wide memory free before the M1/M3 sweep. [Historical-module controls](../results/week2-d2-m1-m4/regression-legacy-controls.log) · [Resource sample](../results/week2-d2-m1-m4/resource-before-m1-m3.log)

From the repository root, use the isolated source explicitly. Choose fresh paths for output. Use the existing TensorFlow export environment without installing into or modifying any VWW environment.

    cd "$HOME/Desktop/tinyfault"
    d="$PWD/results/week2-d2-m1-m4"
    py="$HOME/miniconda3/envs/mlenv/bin/python"
    scratch=$(mktemp -d /tmp/tinyfault-d2-replay.XXXXXX)
    mkdir "$scratch/numba"
    export PYTHONPATH="$d/worktree-v1/src" CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
    export VECLIB_MAXIMUM_THREADS=1 NUMBA_CACHE_DIR="$scratch/numba"
    /usr/sbin/taskpolicy -b "$py" -B "$d/run_regressions.py"
    /usr/sbin/taskpolicy -b "$py" -B "$d/full_recheck.py" M4-Q1-1 --output "$scratch/m4.json"
    /usr/sbin/taskpolicy -b "$py" -B "$d/diagnose.py" --out "$scratch/probe" M2-Q2-4 M3-Q1-3
    /usr/sbin/taskpolicy -b "$py" -B "$d/verify_tflm.py" --reference --out "$scratch/tflm"
    "$py" -B "$d/assemble.py" --out "$scratch/closeout"
    shasum -a 256 -c "$d/SHA256SUMS.txt"

The final M1 slot procedure requires the independently verified final production checkpoint and its SHA-256. Keep a new output file per seed/profile. The command verifies checkpoint identity and the complete split before running the original independent comparators. An exit code of 1 reports a numerical failure with a saved receipt.

    /usr/sbin/taskpolicy -b "$py" -B "$d/validate_checkpoint.py" \
      --model M1 --profile "$profile" --seed "$seed" --checkpoint "$final_best" \
      --sha256 "$verified_checkpoint_sha256" --output "$scratch/new-m1.json"

For all currently eligible checkpoints, replay the four independent sweeps serially. The output directory must be new or contain only receipts from the same replay.

    mkdir "$scratch/full"
    for model in M1 M2 M3 M4; do
      /usr/sbin/taskpolicy -b "$py" -B "$d/full_sweep.py" "$model" --out "$scratch/full" || break
    done

To reproduce the archived-module controls on the same host, opt into the original source for those invocations.

    for key in M1-Q1-0-amended M2-Q2-3; do
      PYTHONPATH="$PWD/src" /usr/sbin/taskpolicy -b "$py" -B "$d/full_recheck.py" "$key" \
        --output "$scratch/legacy-$key.json" || break
    done

The missing checkpoints can be cleared only after their independently verified final receipts exist and pass both gates. TFLite Micro parity is a separate integer correctness check. It cannot grant float-QAT agreement credit.
