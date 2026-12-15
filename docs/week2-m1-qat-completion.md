# Week 2 M1 QAT production · five-seed one-epoch cohort

**Operationally complete as of December 15, 2026.** Ten verified ResNet8 checkpoints cover seeds 0–4 for Q1 (W8/A8) and Q2 (W4/A8). Each completed one epoch and 352 optimizer updates from the matching Week 1 FP32 checkpoint. Q1's mean validation change was -0.580 pp, inside the authorized 2.5-point loss limit. The older 30-epoch Q1 seed 0 remains historical evidence and contributes no row to these aggregates. The original 30-epoch, 0.01 learning-rate protocol remains a separate strict result. [Machine-readable results](../results/week2-m1-qat-completion/summary.json) · [Per-seed data and checkpoint hashes](../results/week2-m1-qat-completion/per_seed_metrics.csv)

## Accuracy

Accuracy was measured on the frozen 5,000-image validation and 10,000-image held-out test splits. All ten checkpoints were locked before held-out scoring. The Q1 representative was selected by ascending integer validation accuracy, with seed as the tie-breaker, then taking the middle of five.

| Profile | Validation mean ± sample SD | Test mean ± sample SD | Validation change from matched FP32 | Test change from matched FP32 |
|---|---:|---:|---:|---:|
| FP32 | 89.46% ± 0.36 pp | 88.89% ± 0.26 pp | — | — |
| Q1 | 88.88% ± 0.39 pp | 88.54% ± 0.24 pp | -0.580 pp | -0.352 pp |
| Q2 | 83.16% ± 3.35 pp | 82.44% ± 2.81 pp | -6.292 pp | -6.452 pp |

| Seed | FP32 validation / test | Q1 validation / test | Q2 validation / test | Q1 / Q2 training seconds |
|---:|---:|---:|---:|---:|
| 0 | 89.62% / 89.06% | 89.00% / 88.59% | 84.62% / 83.45% | 470.8 / 493.0 |
| 1 | 89.32% / 88.68% | 88.66% / 88.45% | 80.62% / 80.46% | 488.5 / 492.2 |
| 2 | 89.90% / 89.21% | 89.30% / 88.84% | 86.02% / 84.68% | 491.8 / 491.5 |
| 3 | 89.50% / 88.93% | 89.10% / 88.63% | 85.92% / 85.03% | 549.1 / 644.1 |
| 4 | 88.94% / 88.57% | 88.32% / 88.18% | 78.64% / 78.57% | 629.1 / 633.4 |

## Recipe and execution

The selected recipe uses folded ResNet8, SGD with learning rate 0.0001, momentum 0.9 and convolution/dense weight decay 0.0005. It retains batch size 128, seeded ordering and augmentation, the original activation observer and clipping refresh, cross-entropy, and a cosine step after epoch 1. Checkpoint selection uses the fixed final epoch after the clipping refresh. The implementation uses one background CPU thread and Python 3.12.12 with PyTorch 2.10.0. [Frozen configuration](../results/week2-m1-qat-completion/protocol.json) · [Cohort extension](../results/week2-m1-qat-completion/extension.json)

The earlier three-epoch pilots reached 89.00% Q1 and 84.62% Q2 after their first epoch. The 16-step feasibility checks used the same training samples and a fixed 128-image validation prefix for both layouts. The two layouts produced equal per-profile prefix counts. The measured layout difference was under 2%, and the existing NCHW layout was retained. [Benchmark measurements](../results/week2-m1-qat-completion/benchmark_comparison.csv)

| Profile | Layout | Updates/s | Projected seconds per 352 updates | Correct on validation prefix | Certified |
|---|---|---:|---:|---:|---|
| Q1 | NCHW | 0.788 | 446.7 | 114/128 | Yes |
| Q1 | NHWC | 0.788 | 446.5 | 114/128 | Yes |
| Q2 | NCHW | 0.801 | 439.6 | 105/128 | Yes |
| Q2 | NHWC | 0.812 | 433.6 | 105/128 | Yes |

The ten production training loops took 89.7 minutes in total, with 7.8–10.7 minutes per seed. Peak process high-water memory was 1.23 GiB. During the sampled training interval, system-wide free memory was 55–62% and the one-minute load reached 4.61. These are host observations. They provide no per-process VWW slowdown measurement. GPU usage was zero. [Resource log](../results/week2-m1-qat-completion/resource.jsonl)

Q1 seed 1's initial forward failed before any optimizer update. A stem bias would have required 4.09 billion codes in int32. The overflow-only fallback raised its channel 3 weight scale from approximately 1.757×10⁻⁸ to 3.349×10⁻⁸, reserving room for the centered dot product. The same channel required the guard after the clipping refresh. The other nine completed with no correction. All ten final graphs certify at their trained scales. The continuation reused the completed validation receipts and replayed the interrupted Q1 seed 4 validation. Each locked checkpoint has one completed held-out scoring receipt. [Overflow evidence](../results/week2-m1-qat-completion/fallback.json) · [Checkpoint and score audit](../results/week2-m1-qat-completion/deployment_verification/handoff.json)

## Deployment and downstream use

- The Q1 median is seed **0** at **89.00%** validation accuracy. Its export matched the pinned TFLite Micro host runner on **1,000 validation images**, including intermediate and final codes and **14** checked fixed-point parameter frames. [Median parity receipt](../results/week2-m1-qat-completion/deployment_verification/median/parity.json) · [TFLite model](../results/week2-m1-qat-completion/deployment_verification/median/model.tflite)
- All ten checkpoint graphs pass the stock simulator's clean-range int32 certification. Their per-channel scales, multipliers, shifts, weight zero points and activation domains are recorded alongside integer weights and biases. The accelerated evaluator uses exact binary64 dot products over bounded integers and integer requantization. Across a fixed 32-image probe per checkpoint, every stored tensor matched the stock simulator. Median probe speedup was 2.84×. The full scores use the accelerated clean path. Q2 deployment is through the integer simulator. [Deployment verification](../results/week2-m1-qat-completion/deployment_verification/)
- The fault smoke checks observed an activation bit flip after requantization and fused ReLU at the first consumer, plus zero-fault weight identity. A two-image mixed-width smoke on a temporary copy of the Q1 median also passed with a W4 stem and W8 remaining layers. [Handoff checks](../results/week2-m1-qat-completion/deployment_verification/handoff.json)
- Each graph has 77,360 weights and 346 biases for 12,501,632 MACs per image. Packed logical weight storage is 77,360 bytes in Q1 and 38,680 bytes in Q2. The largest stored A8 tensor is 16,384 bytes per image. The Q1 FlatBuffer is 92,728 bytes. Packed weights and largest activation are component sizes. Runtime arena size is outside these measurements. [Per-seed complexity](../results/week2-m1-qat-completion/per_seed_metrics.csv)

## Reproduction and integrity

A clean replay uses the same archived initializers, local CIFAR-10 data, source hashes and pinned offline AMD64 TFLite Micro runner. Run the following sequentially on macOS with the same Python environment. The recovery entry point enables the recorded integer-overflow fallback for seeds 0–2 on a clean replay. The recorded production run had already saved seed 0 before that fallback was introduced.

```sh
set -eu
source_dir="$PWD/results/week2-m1-qat-completion"
replay_dir=$(mktemp -d "$PWD/results/m1-qat-replay.XXXXXX")
mkdir "$replay_dir/inputs" "$replay_dir/checkpoints" "$replay_dir/deployment_verification"
cp "$source_dir/"*.py "$source_dir/protocol.json" "$source_dir/fast.c" "$replay_dir/"
clang -O3 -dynamiclib "$replay_dir/fast.c" -o "$replay_dir/fast.dylib"
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
m1_background_python() {
    script_name=$1
    shift
    /usr/sbin/taskpolicy -b "$HOME/miniconda3/envs/mlenv/bin/python" -B "$replay_dir/$script_name" "$@"
}
m1_background_python monitor.py &
m1_background_python train_m1.py bench
m1_background_python extend.py freeze
m1_background_python guard.py
m1_background_python recover.py
m1_background_python extend.py run
m1_background_python score.py validation
m1_background_python select_median.py freeze
m1_background_python parity.py
m1_background_python score.py test
m1_background_python verify_handoff.py
m1_background_python finish.py
shasum -a 256 -c "$source_dir/SHA256SUMS.txt"
```

The handoff audit independently rebuilt confusion counts from the saved integer codes and frozen labels. It verified 40 checkpoint files across the four saved steps per seed. [Audit receipt](../results/week2-m1-qat-completion/deployment_verification/handoff.json) · [SHA-256 inventory](../results/week2-m1-qat-completion/SHA256SUMS.txt)
