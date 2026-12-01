# Week 1 Plan: Data Pipelines and FP32 Reference Models

*prepared 21 November 2026*

## 1. Context and goal of the week

This project builds a method to make small neural networks that run on microcontrollers robust to memory bit errors: software fault injection measures how sensitive each layer is, and more sensitive layers get more bits. Every later step needs unquantized reference models (FP32, 32-bit floating point).

**Week 1 goal:** by the end of the week, the 5 datasets load with fixed, reproducible splits; the 5 models in this document (M1–M5) are defined exactly as in Section 4; and each model has been trained in FP32 with 5 different random seeds, giving 25 reference models. These models are the starting point for quantization in week 2.

## 2. Scope

| In scope (week 1) | Out of scope (later weeks) |
| --- | --- |
| Code repository structure, YAML config files, results logging and seed control; environment set up on the cloud GPU | Quantization (converting weights and activations to low-bit integers) |
| Loaders and preprocessing for the 5 datasets, with fixed split files | Bit-fault injection and layer sensitivity analysis |
| Definitions of the 5 models, with automatic checks of parameter count and MAC count | Running and measuring on a microcontroller board |
| FP32 training: 5 models × 5 seeds; building the reference results table | Neural architecture search (NAS) |

## 3. Datasets

| Dataset and task | Input and preprocessing | Data split (fixed; ID lists stored in the repo) | Main metric |
| --- | --- | --- | --- |
| **CIFAR-10**, image classification, 10 classes | 32×32×3 images; per-channel normalization; augmentation: random crop with 4-pixel padding and horizontal flip | 45k train and 5k validation from the official train set (stratified by class, fixed seed); official 10k test set | Top-1 accuracy |
| **Speech Commands v2**, keyword spotting | 1 s audio at 16 kHz; 10 MFCC coefficients, 40 ms window, 20 ms hop → 49×10; augmentation: background noise and time shift up to 100 ms | Official validation and test lists; 12 classes: yes, no, up, down, left, right, on, off, stop, go, unknown, silence | Top-1 accuracy |
| **ToyADMOS (ToyCar)**, machine-sound anomaly detection | Data from the DCASE 2020 Task 2 development set; 128 log-mel bands (n_fft = 1024, hop 512); 5 consecutive frames → 640-dim vector; anomaly score = mean reconstruction error over a clip's frames | Train only on normal clips from the `train` part; `test` clips split half validation, half test, stratified by machine ID and label | AUC |
| **UCI HAR**, activity recognition, 6 classes | 9 raw inertial channels (body acceleration, gyroscope, total acceleration; 3 axes each) × 128 samples (2.56 s at 50 Hz); per-channel standardization | Official subject split: 21 subjects train, 9 test; 4 of the 21 (fixed seed) for validation | Macro-F1 |
| **MIT-BIH Arrhythmia**, heartbeat classification | Lead MLII; 0.5–40 Hz band-pass filter; 256-sample window around the R peak (90 before, 166 after); per-beat z-normalization; labels mapped to the 5 standard AAMI classes: N, S, V, F, Q | Inter-patient DS1/DS2 split (de Chazal, 2004): DS1 records for training, DS2 for testing, no shared patients; paced records 102, 104, 107, 217 removed; 4 DS1 records (fixed seed) for validation | Macro-F1 over N, S, V, F |

## 4. Models

Each layer with weights is followed by BatchNorm and ReLU (except the output layer); padding is `same` and stride is 1 unless "/2" is shown. M1–M3 and their quality targets come from the [MLPerf Tiny](https://github.com/mlcommons/tiny) benchmark; M4 and M5 have no external target, so this week's FP32 result becomes their reference.

| Model | Architecture | Params* | MACs** | FP32 quality target |
| --- | --- | --- | --- | --- |
| **M1: ResNet-8** (CIFAR-10) | Conv3×3(16) → 3 residual stacks of 16, 32, 64 channels (2×Conv3×3 each; stacks 2–3 start with stride 2 and a Conv1×1/2 shortcut) → AvgPool → Dense(10) | 77,706 | 12.50M | Accuracy ≥ 85% |
| **M2: DS-CNN** (Speech Commands) | Conv10×4/2(64) → 4×[DWConv3×3 → PWConv1×1(64)] → AvgPool → Dense(12) | 22,604 | 2.66M | Accuracy ≥ 90% |
| **M3: FC-AutoEncoder** (ToyADMOS) | 640 → 4×Dense(128) → Dense(8) → 4×Dense(128) → Dense(640, linear) | 265,864 | 0.26M | AUC ≥ 0.85 |
| **M4: 1D-CNN** (UCI HAR) | 2×Conv1D k5(32) → MaxPool2 → 2×Conv1D k5(64) → MaxPool2 → GAP → Dense(6) | 37,862 | 2.81M | No external target |
| **M5: 1D-CNN** (MIT-BIH) | Conv1D k7(16) → MaxPool2 → Conv1D k5(32) → MaxPool2 → Conv1D k5(64) → MaxPool2 → Conv1D k3(64) → GAP → Dense(32) → Dense(5) | 27,621 | 1.41M | No external target |

\* Parameter count after folding BatchNorm into weights and biases.
\*\* MAC = multiply-accumulate operation (one multiplication plus one addition, `a += w × x`). The column gives the number of MACs for one inference on one input; it measures compute cost and roughly predicts latency on a microcontroller.
GAP: global average pooling; DW/PW: depthwise and pointwise convolution.

### Training recipes

All runs execute on the cloud GPU.

| Model | Optimizer | Learning rate | Epochs | Batch | Loss |
| --- | --- | --- | --- | --- | --- |
| M1 | SGD, momentum 0.9, weight decay 5e-4 | 0.1, cosine decay | 200 | 128 | Cross-entropy |
| M2 | Adam | 1e-3, ×0.1 at epochs 20 and 30 | 36 | 100 | Cross-entropy |
| M3 | Adam | 1e-3, constant | 100 | 512 | Reconstruction MSE |
| M4 | Adam | 1e-3, cosine decay | 100 | 64 | Cross-entropy |
| M5 | Adam | 1e-3, cosine decay | 60 | 256 | Weighted cross-entropy (inverse class frequency) |

## 5. Experiments

1. **FP32 reference training:** 5 models × 5 seeds (0–4) = 25 runs. Each run's final model is the checkpoint with the best validation metric. The test metric is computed once for that final model and recorded; no decision is based on it.
2. **Sanity checks before the full runs:** overfit a single batch for each model (training loss should approach zero); repeat a short run with the same seed in deterministic mode (metric difference ≤ 0.1); deliberately kill a run and resume it from the last checkpoint.
3. **Logged for every run:** config, seed, code version (git hash), validation and test metrics, training time, all in one results file (Parquet).

## 6. Deliverables and Definition of Done

| ID | Deliverable | Definition of Done (all must hold) |
| --- | --- | --- |
| D1 | Code repo and environment | Any model trains with one command, `train.py --config <file>`; environment file with pinned versions; runs on the cloud GPU; resume after session interruption tested |
| D2 | Loaders and split files | Split files committed with checksums; zero overlap between UCI HAR train/validation/test subjects and between DS1 and DS2 patients; input shapes checked by unit tests (32×32×3, 49×10, 640, 128×9, 256); per-class sample counts reported for every split |
| D3 | Model definitions | Parameter and MAC counts exactly match the table in Section 4 (checked automatically by a script) |
| D4 | 25 FP32 reference models | Mean over 5 seeds on validation: M1 ≥ 85%, M2 ≥ 90%, M3 AUC ≥ 0.85; seed-to-seed standard deviation below 1 metric point for all 5 models (0.01 for AUC); each model saved with its config, seed and git hash |
| D5 | FP32 reference results table | Mean ± standard deviation of validation and test metrics per model, generated directly from the results file by a script; no numbers entered by hand |
| D6 | Weekly report | One page: status of D1–D5, GPU hours used, deviations from plan and their impact on week 2 |

**The week is done when** D1–D6 all hold. If M1 has not reached its target by the end of the week, week 2 starts with M2–M5 while M1 training continues in parallel after its recipe is reviewed.

## 7. Risks this week

- **GPU time:** all 25 runs share limited cloud GPU, and each session lasts at most 12 hours. M1 (200 epochs × 5 seeds) is the bottleneck, so its runs start as soon as its loader and sanity checks pass; the small models (M3–M5) fill the gaps; every run checkpoints every 10 minutes.
- **MIT-BIH segmentation** and mapping labels to AAMI classes is error-prone: class counts in DS1 and DS2 are compared with published tables.
- **Data leakage** in subject- or patient-based splits: the automatic overlap test in D2 is mandatory.
