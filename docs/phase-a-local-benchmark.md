# Phase A — Native M4 benchmark and execution environment

On December 10, 2026, the user confirmed that the research supervisor approved CPU or Apple MPS training on the MacBook Air alongside Kaggle GPU training. This changes the cloud-GPU execution requirement for the remaining models. Each model uses one validated backend and runtime for all five seeds. The frozen architecture, data, preprocessing, training, and evaluation settings apply, including selection by validation and evaluating the selected checkpoint on test once. The existing M1 campaign remains the T4 reference.

## Hardware and method

The MacBook Air has an Apple M4 with 10 CPU cores, 8 GPU cores, and 16 GB unified memory. The native environment was macOS 27.0.1, Python 3.12.12, PyTorch 2.10.0, NumPy 2.3.4, and PyArrow 22.0.0. Timing used 4 PyTorch CPU threads. The restricted shell could use CPU, but only the native probe outside that sandbox could open Metal. MPS ran with CPU fallback and fast math disabled.

M4 used the released HAR data, seed 0, batch size 64, 5,899 training examples, and the 1,453-example validation split. The regenerated dataset manifest matched the committed one. Each short run used 93 updates with the ordinary optimizer, scheduler, and checkpoint code. The timings are from the existing TrainingSession in diagnostic mode. Its test callback returned a placeholder to exercise the diagnostic ledger, and no held-out test data was evaluated. The scientific aggregator excluded all these rows. The first 10 steps of each run were omitted from the batch percentile summaries.

| Baseline metric | Mac CPU | Apple MPS |
| --- | ---: | ---: |
| First / repeat epoch | 7.443 / 6.502 s | 6.032 / 4.876 s |
| First / repeat validation | 1.061 / 0.964 s | 0.448 / 0.290 s |
| First / repeat median batch | 50.6 / 55.3 ms | 32.4 / 37.6 ms |
| First / repeat p95 batch | 90.4 / 60.9 ms | 36.8 / 49.0 ms |
| First / repeat validation macro-F1 | 0.76592608 | 0.76590203 |

## Reproducibility and support

The original CPU run matched its fresh-process repeat exactly. After the pause at step 40, all compared training state and output traces matched except the known extra private iterator seed draw. The engine now restores that private generator around reconstruction of a partly consumed iterator. The CPU checkpoint regression verifies exact private and global RNG equality. Native MPS completed a fresh-process baseline, repeat, and step-40 interruption and recovery. The MPS model, optimizer, scheduler, sampler, all RNG streams, validation and loss traces, and final position matched exactly across those runs.

The runtime accepts `--device mps`, fails if the native device is inaccessible or if CPU fallback/fast math is enabled, and records the Apple GPU and MPS RNG state. Existing checkpoints lack the MPS RNG field and cannot be relabeled as MPS runs. Exact resume still requires the source, device, environment, scientific config and dataset saved with the original run.

An isolated strict FP32 probe ran 25 Adam updates per backend on a frozen-size batch per model. The relative/absolute smoke tolerance for the initial CPU versus MPS outputs was `1e-4` / `1e-5`. All passed, including finite loss and gradients, MPS RNG restoration, M2 dropout/depthwise convolutions, M5 weighted loss, and M4/M5 one-dimensional convolutions and pooling. M2/M3 probe inputs were synthetic. M4/M5 came from the training split. These fixed-batch timings exclude the real loader and validation.

| Model | CPU median update | MPS median update |
| --- | ---: | ---: |
| M2 | 577.0 ms | 63.1 ms |
| M3 | 8.15 ms | 35.5 ms |
| M4 | 52.6 ms | 20.4 ms |
| M5 | 128.1 ms | 46.3 ms |

M4's matched single-epoch validation difference was 0.00002405 macro-F1. The frozen repeatability tolerance of 0.001 applies to repeats within one environment. The two backends produced distinct weights and training traces. The short comparison supports choosing a backend for a whole cohort and does not establish interchangeable trajectories or full-campaign seed dispersion.

[Raw Phase A diagnostics and harnesses](../results/local-preparation-20261210/phase-a/)

## Sustained timing and projection

| Metric | Mac CPU | Apple MPS |
| --- | ---: | ---: |
| Sustained diagnostic | 120.06 s, 19 complete epochs | 75.03 s, 26 complete epochs |
| Median sustained epoch | 6.203 s | 2.801 s |
| First / last five median epochs | 6.134 / 6.261 s | 2.751 / 2.849 s |
| Median validation | 1.015 s | 0.136 s |
| Median checkpoint write | 8.0 ms | 19.6 ms |
| Process peak RSS | 730 MiB | 885 MiB |
| Sampled MPS driver allocation | — | 56 MiB |
| Projected 100 epochs | 10 min 20 s | 4 min 40 s |
| Projected five seeds | 51 min 42 s | 23 min 20 s |

Projections multiply sustained elapsed time per completed epoch by the frozen epochs and seed count. Add environment and data setup, the final test pass, and any recovery downtime. macOS reported nominal thermal state throughout both probes. Median time in the final five epochs rose by about 2% on CPU and 4% on MPS. These observations cover approximately two minutes on CPU and 75 seconds on MPS. Sustained behavior over an entire five-seed campaign remains unmeasured. MPS is the fastest validated local route for M4 at approximately 2.2× the observed CPU epoch rate.

## Supplemental M5 comparison on real MIT-BIH data

The same harness ran one frozen-batch epoch on CPU and MPS, with 154 training updates and the complete fixed validation split. The regenerated MIT-BIH manifest matched the canonical one. Validation had 6 S beats and 3 F beats. The diagnostic ledger used the same held-out-test placeholder as M4.

| Metric | Mac CPU | Apple MPS |
| --- | ---: | ---: |
| First epoch / MPS repeat | 23.353 s | 11.066 / 8.447 s |
| First-run median / p95 batch | 126.2 / 134.2 ms | 44.7 / 51.7 ms |
| First-run validation | 3.523 s | 0.450 s |
| Median checkpoint write | 7.3 ms | 23.1 ms |
| Process peak RSS | 788 MiB | 994 MiB |
| Sampled MPS driver allocation | — | 97 MiB |
| Projected 60 epochs | 23 min 21 s | 8 min 27 s to 11 min 04 s |
| Projected five seeds | 1 h 57 min | 42 to 55 min |

Mac MPS repeated exactly in a fresh process. Recovering a separate run from the step-70 checkpoint matched the MPS reference's weights, optimizer, scheduler, sampler, all RNG streams and metric/loss traces. CPU and MPS differed by about 0.010 macro-F1 after one epoch. The backend recommendation comes from elapsed time and within-backend reproducibility. The early validation difference reinforces keeping one backend per model cohort. macOS reported nominal thermal state during the bounded M5 tests. Campaign-length behavior is unmeasured.
