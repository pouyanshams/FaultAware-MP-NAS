# TinyFault Week 2 — Final five-seed evidence for M2 and M4

## Scope and research question

We studied how static quantization affects clean predictive quality and sensitivity to logical storage faults in a keyword-spotting network and a human-activity classifier. The final release covers **80 QAT runs per model, 160 numerical comparisons, 7,200 fault trials and 691,200 sample-trial predictions**. The training cohort contains five paired seeds for each of 16 profiles. The fault results cover all 160 trained checkpoints. All 691,200 scheduled predictions were available and no trial recorded a checked execution error in this scope. The final M2 seed added 720 trials and 69,120 sample-trial observations. [Coverage](coverage.json) · [Per-checkpoint results](qat-per-seed.csv) · [Fault observations](fault-per-trial.csv) · [Independent audit of the last 720 trials](independent-fault-audit.json)

## Datasets, preprocessing and architectures

| Item | M2 | M4 |
| --- | --- | --- |
| Dataset and task | Speech Commands V2, v0.02, keyword spotting | UCI HAR, original 2012, human activity recognition |
| Train / validation / held-out | 36,923 / 4,445 / 4,890 utterances | 5,899 / 1,453 / 2,947 windows |
| Split | Official word lists, disjoint speakers and separate background-file partitions | Subject-disjoint 17/4/9 subjects, using the official test cohort |
| Inputs | Mono 16 kHz audio, right-zero-padded or truncated to 16,000 samples, mapped to 1 × 49 × 10 MFCCs | Nine inertial channels × 128 samples at 50 Hz |
| Labels | yes, no, up, down, left, right, on, off, stop, go, unknown, silence | walking, walking upstairs, walking downstairs, sitting, standing, laying |
| Architecture | DS-CNN with a 64-channel 10 × 4 stem at stride 2 and four 3 × 3 depthwise / 1 × 1 pointwise blocks. Batch normalization and ReLU, 0.2 stem and 0.4 pre-pool dropout, 25 × 5 global average pooling and a 12-output affine head. | 1D CNN with four same-padded kernel-5 convolutions, channels 9→32→32→64→64. Batch normalization and ReLU, stride-2 max pooling after convolutions 2 and 4, global average pooling and a six-output affine head. |
| Trainable FP32 parameters | 23,180 | 38,054 |
| Folded weights + biases | 22,016 + 588 = 22,604 | 37,664 + 198 = 37,862 |
| Affine MACs per example | 2,656,768 | 2,806,144 |
| Largest single affine output | 8,000 elements (32,000 bytes in FP32) | 4,096 elements (16,384 bytes in FP32) |

M2 uses an uncentered 640-sample periodic Hann frame, 320-sample hop, 1,024-point FFT and power spectrum. Its 40 HTK Mel filters span 20–4,000 Hz. Natural log uses a floor of 10⁻¹⁰, followed by orthonormal DCT-II and the first ten coefficients including C0. Training uses zero-filled time shifts of up to 1,600 samples and background augmentation, with no feature normalization. M4 uses body acceleration, body gyroscope and total acceleration on three axes each. It applies train-only fitted per-channel mean and population standard deviation, epsilon 10⁻⁸, and uses no augmentation.

The largest single affine output and hypothetical packed payloads describe individual tensors. End-to-end peak memory also depends on buffer lifetimes, scratch and the backend. [M2 configuration](../../configs/m2_dscnn.yaml) · [M4 configuration](../../configs/m4_har_cnn.yaml) · [Dataset documentation](../../docs/dataset-documentation.md) · [Complexity and storage estimates](model-complexity.csv)

## FP32 and static QAT protocol

Week 1 FP32 initializers used seeds 0–4. M2 used 36 epochs, Adam with learning rate 0.001 and tenfold decays at epochs 20 and 30, and batch size 100. M4 used 100 epochs, Adam at 0.001 with cosine decay to zero, and batch size 64. The frozen paired-static-v1 design pairs each QAT seed with a different original initializer **42→0, 256→1, 512→2, 1024→3 and 2027→4**. Every QAT run uses 50 epochs and reports epoch 50. QAT uses Adam at a constant 0.0001 with betas 0.9 and 0.999, epsilon 10⁻⁸, zero weight decay, mean cross-entropy without label smoothing, seeded shuffle and batch sizes of 100 (M2) and 64 (M4). Held-out scores are read from existing evaluation receipts.

W, A and B refer to weights, activations and folded biases. Each isolated family varies one role over 4, 8, 12 and 16 bits, with the other two in FP32 pass-through (32). Joint profiles use the same reduced width for all three roles. The frozen quantizers use half-away-from-zero rounding, integer range clipping and fake-quantized forward values with a straight-through estimator. Weight scales are per output channel, activation scales are per tensor with a 0.99 EMA, and biases use their own logical quantization lattice. Activation quantization is affine for 4, 8 and 12 bits and symmetric for 16 bits. A bias lattice generally differs from the integer accumulator product scale. [Frozen model configurations](../../configs/) · [Paired QAT recipes and initializer hashes](paired-training-recipes.json) · [Logical representation specification](../week2-m2-m4-technical-closure/quantized-representation-specification.md) · [Bias and accumulator analysis](../week2-m2-m4-technical-closure/bias-and-overflow-policy.md)

## Main findings

- **Clean performance.** Across five seeds, M2 validation accuracy was 49.33 ± 16.08% for A4, 42.52 ± 9.30% for Joint4 and 93.33 ± 0.15% for A8. Relative to the paired FP32 seeds, average validation accuracy fell 44.06 pp for A4 and 50.88 pp for Joint4. M4 A4 and Joint4 averaged 90.50% and 89.98% validation accuracy, 5.91 and 6.43 pp below the respective paired FP32 means. [QAT aggregates](qat-summary.csv) · [Paired changes and intervals](qat-minus-fp32.csv)
- **M2 A4 collapse.** Seed 2027 fell from a 64.66% validation peak at epoch 7 to the official 22.43% validation accuracy, 22.99% test accuracy and 17.12% validation Macro-F1 at epoch 50. On the full validation split, 85.49% of examples shared a maximum logit across classes. In the 96-utterance diagnostic slice, the hidden `_9_0` quantization step grew from 4.184 to 92.145, and the quantized zero fraction rose from 83.65% to 98.14%. Bypassing the output quantizer in a separate validation-only probe eliminated the ties and recovered accuracy to 31.81%. This partial recovery supports reduced output resolution as one contributor. The initiating cause remains unresolved. Joint4 for the same seed finished at 29.74% validation and 26.75% test accuracy, with 76.58% tied maxima in validation replay. The A4 intervention gives no causal identification for Joint4. [Training trajectories](figures/a4-training-trajectories.png) · [Observer scales](figures/a4-observer-scales.png) · [Activation diagnostic](figures/a4-activation-drift.png) · [Confusion matrices](figures/a4-a4-validation-confusion.png) · [Official metrics](qat-per-seed.csv) · [Diagnostic source tables](a4-diagnostics/)
- **Fault sensitivity.** At BER 10⁻³, M2 activation faults lowered Macro-F1 by 84.98 ± 2.73 pp for A16 and 84.96 ± 2.75 pp for Joint16. The largest M4 activation loss at that BER was 4.61 ± 2.85 pp for Joint4. The largest observed mean weight losses were 3.99 pp for M2 and 1.09 pp for M4, both Joint4. The largest mean bias losses were 1.30 pp for M2 B8 and 0.02 pp for M4 Joint4 under these conditions. The role, injection persistence, checkpoint and task all affect interpretation. These observations support neither a universal width ranking nor a causal explanation based on architecture alone. [Role-by-BER comparisons](cross-model-comparison.md) · [Fault aggregates](fault-summary.csv) · [Macro-F1 curves](figures/fault-rate-curves.png) · [Accuracy curves](figures/fault-rate-accuracy-curves.png)
- **D2 and deployment.** The 160 independent full-validation comparisons met the threshold of at least 99.9% decision agreement and an absolute primary metric gap of at most 0.1 pp. In total, 471,837 of 471,840 decisions agreed. The maximum absolute logit discrepancy was 15.1926. The mixed FP32/FP64 reference uses independent encoding and explicit affine computations and has no claim of bit-exact score agreement. All ten Joint16 checkpoints across M2 and M4 exceeded the conservative signed INT32 accumulator bound. This bound indicates potential overflow and does not measure an observed wraparound rate. The separate checked INT64 diagnostic covers code-domain products with floating epilogues. No extended profile has demonstrated faithful TFLite Micro deployment. The historical W8/A8/B32 control has a different bias representation and is outside this matrix. [D2 results](d2-validation.csv) · [Numerical audit](../week2-m2-m4-technical-closure/numerical-discrepancy-audit.md) · [Native export analysis](../week2-m2-m4-technical-closure/native-export-analysis.md)

## Fault experiment and statistical interpretation

The logical experiment uses signed two's-complement words at the specified bit width and sparse XOR masks over eligible codes. FM2 applies an activation mask drawn separately for each validation example. FM3 holds a parameter mask (weights or biases) fixed across all 96 validation examples in a trial. Integer word locations and bit positions are independently sampled at BER 10⁻⁵, 10⁻⁴ or 10⁻³, with ten repetitions per condition and deterministic SHA-256-derived PCG64 streams. The changed words are decoded using the frozen scales and zero points before the reference arithmetic. FP32 roles, physical memory behavior, packing, scale faults and accumulator faults fall outside this campaign.

Each model has 24 eligible profile-role conditions per seed (12 isolated profiles × 1 role + 4 joint profiles × 3 roles). The inventory is 2 models × 5 seeds × 24 conditions × 3 BERs × 10 repetitions = 7,200 trials. Each trial covers 96 examples, for 691,200 sample-trial observations. Macro-F1 gives every class equal weight. Degradation is clean minus faulty score in percentage points. The primary uncertainty summary averages trials within a seed and estimates between-seed variation from the five means. Pointwise t intervals describe the observed training-seed variation on fixed fixtures. Repeated observations share examples and models. Matching across seed IDs enables descriptive model contrasts on different tasks and different fixtures, with no paired-subject interpretation.

M2 also retains its previously documented frontend practical deviation. The maximum absolute feature discrepancy across 4,445 validation examples was 0.0005903244, above the original 10⁻⁵ feature tolerance. The two paths agreed on all 22,225 decisions across the five FP32 initializers on that split. [Frontend comparison](frontend-comparison.json) This supports the scoped practical acceptance and leaves feature equality unverified. Earlier historical fault results include 720 M2 seed-42 trials retained only as scalar metrics. Saved output and mask coverage is richer for Seed 2027. [Trial-level data](fault-per-trial.csv) · [Fault statistics by seed](fault-per-seed.csv) · [Matched comparison](cross-model-comparison.md) · [Reproduction and evidence sources](reproduction.md)

## Final FP32 and QAT tables

The baseline fields marked unavailable lack comparable saved held-out evidence in the verified FP32 records. The release uses historical receipts and does not estimate those metrics.

| FP32 | Validation accuracy | Test accuracy | Validation Macro-F1 | Test Macro-F1 |
| --- | --- | --- | --- | --- |
| M2 | 93.39483 ± 0.10859 | 92.72802 ± 0.94453 | 93.36871 ± 0.10598 | Unavailable |
| M4 | 96.40743 ± 0.83216 | Unavailable | 96.65840 ± 0.75443 | 93.21703 ± 0.86675 |

Each QAT row summarizes five paired runs. Accuracy and Macro-F1 are percentages, with sample SD in percentage points. Displayed values are rounded to five decimal places. Machine-readable tables retain full saved precision and pointwise 95% Student t intervals across the five seed-level measurements.

| Model | Profile | W/A/B | Validation accuracy | Test accuracy | Validation Macro-F1 | Test Macro-F1 |
| --- | --- | --- | --- | --- | --- | --- |
| M2 | W4 | 4/32/32 | 85.93476 ± 2.44462 | 85.06748 ± 2.35447 | 86.03857 ± 2.19639 | 85.21283 ± 1.99597 |
| M2 | W8 | 8/32/32 | 93.48031 ± 0.16176 | 93.16564 ± 0.37076 | 93.46689 ± 0.16199 | 93.16170 ± 0.34902 |
| M2 | W12 | 12/32/32 | 93.49381 ± 0.13442 | 93.21881 ± 0.40037 | 93.48050 ± 0.13010 | 93.22062 ± 0.37122 |
| M2 | W16 | 16/32/32 | 93.46232 ± 0.24262 | 93.21472 ± 0.37245 | 93.44770 ± 0.24342 | 93.21629 ± 0.34761 |
| M2 | A4 | 32/4/32 | 49.33183 ± 16.07778 | 47.93047 ± 15.04394 | 46.25175 ± 17.48053 | 45.02868 ± 16.30189 |
| M2 | A8 | 32/8/32 | 93.32733 ± 0.15308 | 93.14928 ± 0.38693 | 93.30541 ± 0.16768 | 93.14012 ± 0.36599 |
| M2 | A12 | 32/12/32 | 93.42632 ± 0.20210 | 93.20654 ± 0.31760 | 93.40951 ± 0.21049 | 93.20336 ± 0.29473 |
| M2 | A16 | 32/16/32 | 93.50281 ± 0.19574 | 93.24335 ± 0.41094 | 93.48716 ± 0.20183 | 93.24184 ± 0.38379 |
| M2 | B4 | 32/32/4 | 93.48931 ± 0.18180 | 93.25971 ± 0.44159 | 93.47567 ± 0.17668 | 93.25993 ± 0.41900 |
| M2 | B8 | 32/32/8 | 93.57930 ± 0.24262 | 93.25562 ± 0.39000 | 93.56513 ± 0.23690 | 93.25409 ± 0.36547 |
| M2 | B12 | 32/32/12 | 93.49831 ± 0.18822 | 93.24744 ± 0.41038 | 93.48226 ± 0.19252 | 93.24563 ± 0.38560 |
| M2 | B16 | 32/32/16 | 93.52981 ± 0.20347 | 93.30061 ± 0.35936 | 93.51665 ± 0.20608 | 93.29884 ± 0.33779 |
| M2 | Joint4 | 4/4/4 | 42.51519 ± 9.29950 | 41.09611 ± 9.97926 | 38.75660 ± 10.53628 | 37.60594 ± 10.65444 |
| M2 | Joint8 | 8/8/8 | 93.34983 ± 0.17397 | 93.16155 ± 0.30831 | 93.32802 ± 0.20013 | 93.14916 ± 0.29267 |
| M2 | Joint12 | 12/12/12 | 93.42182 ± 0.24052 | 93.28425 ± 0.43827 | 93.40768 ± 0.24469 | 93.28216 ± 0.41694 |
| M2 | Joint16 | 16/16/16 | 93.49381 ± 0.20021 | 93.23108 ± 0.45796 | 93.47961 ± 0.20383 | 93.23052 ± 0.43407 |
| M4 | W4 | 4/32/32 | 94.23262 ± 1.61214 | 92.53478 ± 0.67823 | 94.54879 ± 1.52482 | 92.63610 ± 0.60852 |
| M4 | W8 | 8/32/32 | 93.14522 ± 1.76179 | 92.05294 ± 0.70951 | 93.45074 ± 1.69418 | 92.17451 ± 0.61449 |
| M4 | W12 | 12/32/32 | 93.15898 ± 1.61375 | 92.03258 ± 0.88042 | 93.47364 ± 1.54513 | 92.16462 ± 0.76793 |
| M4 | W16 | 16/32/32 | 93.20028 ± 1.64702 | 92.04615 ± 0.89024 | 93.51732 ± 1.57660 | 92.17183 ± 0.77814 |
| M4 | A4 | 32/4/32 | 90.50241 ± 0.99139 | 88.17781 ± 0.87063 | 91.21079 ± 0.88798 | 88.39627 ± 0.79580 |
| M4 | A8 | 32/8/32 | 93.33792 ± 1.84954 | 92.14795 ± 0.92076 | 93.64820 ± 1.81490 | 92.27597 ± 0.80426 |
| M4 | A12 | 32/12/32 | 93.13145 ± 1.51286 | 92.15473 ± 0.88466 | 93.44805 ± 1.44273 | 92.27460 ± 0.76482 |
| M4 | A16 | 32/16/32 | 93.06263 ± 1.48839 | 92.12759 ± 0.88713 | 93.37997 ± 1.42041 | 92.24688 ± 0.77233 |
| M4 | B4 | 32/32/4 | 93.28286 ± 1.67496 | 91.95114 ± 1.00701 | 93.57035 ± 1.65664 | 92.07703 ± 0.89440 |
| M4 | B8 | 32/32/8 | 93.22780 ± 1.60418 | 92.04615 ± 0.84581 | 93.54678 ± 1.53440 | 92.18184 ± 0.74127 |
| M4 | B12 | 32/32/12 | 93.13145 ± 1.49475 | 92.11401 ± 0.89797 | 93.45144 ± 1.42430 | 92.23434 ± 0.77728 |
| M4 | B16 | 32/32/16 | 93.18651 ± 1.64241 | 92.09365 ± 0.84526 | 93.50318 ± 1.57265 | 92.21859 ± 0.72904 |
| M4 | Joint4 | 4/4/4 | 89.97935 ± 2.06217 | 87.81812 ± 1.67805 | 90.69887 ± 1.91747 | 88.03457 ± 1.59698 |
| M4 | Joint8 | 8/8/8 | 93.39298 ± 1.85120 | 92.20224 ± 0.90937 | 93.70128 ± 1.82063 | 92.32584 ± 0.78400 |
| M4 | Joint12 | 12/12/12 | 93.20028 ± 1.59441 | 92.13437 ± 0.89244 | 93.51767 ± 1.52434 | 92.25279 ± 0.77435 |
| M4 | Joint16 | 16/16/16 | 93.14522 ± 1.64644 | 92.12080 ± 0.88564 | 93.45845 ± 1.57798 | 92.23952 ± 0.76942 |

## Appendix A — Individual QAT results (%)

| Model | Profile | QAT seed | FP32 seed | Validation accuracy | Test accuracy | Validation Macro-F1 | Test Macro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M2 | W4 | 42 | 0 | 87.01912 | 86.95297 | 86.94777 | 86.82773 |
| M2 | W4 | 256 | 1 | 88.16648 | 86.66667 | 88.24096 | 86.69196 |
| M2 | W4 | 512 | 2 | 87.71654 | 86.72802 | 87.55536 | 86.48016 |
| M2 | W4 | 1024 | 3 | 82.49719 | 82.31084 | 83.17315 | 83.13931 |
| M2 | W4 | 2027 | 4 | 84.27447 | 82.67894 | 84.27560 | 82.92499 |
| M2 | W8 | 42 | 0 | 93.67829 | 92.57669 | 93.63567 | 92.60503 |
| M2 | W8 | 256 | 1 | 93.49831 | 93.08793 | 93.52504 | 93.08797 |
| M2 | W8 | 512 | 2 | 93.29584 | 93.55828 | 93.25760 | 93.52093 |
| M2 | W8 | 1024 | 3 | 93.34083 | 93.25153 | 93.33738 | 93.24194 |
| M2 | W8 | 2027 | 4 | 93.58830 | 93.35378 | 93.57879 | 93.35265 |
| M2 | W12 | 42 | 0 | 93.65579 | 92.55624 | 93.61409 | 92.60373 |
| M2 | W12 | 256 | 1 | 93.49831 | 93.23108 | 93.52589 | 93.23113 |
| M2 | W12 | 512 | 2 | 93.45332 | 93.61963 | 93.41659 | 93.57538 |
| M2 | W12 | 1024 | 3 | 93.29584 | 93.27198 | 93.28677 | 93.26573 |
| M2 | W12 | 2027 | 4 | 93.56580 | 93.41513 | 93.55914 | 93.42715 |
| M2 | W16 | 42 | 0 | 93.74578 | 92.63804 | 93.70510 | 92.67919 |
| M2 | W16 | 256 | 1 | 93.58830 | 93.19018 | 93.61107 | 93.19053 |
| M2 | W16 | 512 | 2 | 93.29584 | 93.64008 | 93.25635 | 93.60453 |
| M2 | W16 | 1024 | 3 | 93.13836 | 93.19018 | 93.13157 | 93.18480 |
| M2 | W16 | 2027 | 4 | 93.54331 | 93.41513 | 93.53443 | 93.42240 |
| M2 | A4 | 42 | 0 | 56.08549 | 53.78323 | 53.24642 | 51.45003 |
| M2 | A4 | 256 | 1 | 64.74691 | 62.51534 | 63.39097 | 60.93579 |
| M2 | A4 | 512 | 2 | 48.88639 | 46.58487 | 45.73677 | 43.82098 |
| M2 | A4 | 1024 | 3 | 54.51069 | 53.78323 | 51.76867 | 50.96427 |
| M2 | A4 | 2027 | 4 | 22.42970 | 22.98569 | 17.11592 | 17.97232 |
| M2 | A8 | 42 | 0 | 93.45332 | 92.55624 | 93.41153 | 92.57459 |
| M2 | A8 | 256 | 1 | 93.43082 | 93.29243 | 93.43584 | 93.28730 |
| M2 | A8 | 512 | 2 | 93.07087 | 93.61963 | 93.02039 | 93.57287 |
| M2 | A8 | 1024 | 3 | 93.36333 | 93.08793 | 93.35948 | 93.07403 |
| M2 | A8 | 2027 | 4 | 93.31834 | 93.19018 | 93.29984 | 93.19179 |
| M2 | A12 | 42 | 0 | 93.67829 | 92.71984 | 93.63724 | 92.75107 |
| M2 | A12 | 256 | 1 | 93.52081 | 93.08793 | 93.54323 | 93.08435 |
| M2 | A12 | 512 | 2 | 93.13836 | 93.53783 | 93.09268 | 93.49419 |
| M2 | A12 | 1024 | 3 | 93.45332 | 93.39468 | 93.44245 | 93.39270 |
| M2 | A12 | 2027 | 4 | 93.34083 | 93.29243 | 93.33194 | 93.29450 |
| M2 | A16 | 42 | 0 | 93.74578 | 92.61759 | 93.70814 | 92.65515 |
| M2 | A16 | 256 | 1 | 93.63330 | 93.21063 | 93.65781 | 93.20702 |
| M2 | A16 | 512 | 2 | 93.31834 | 93.76278 | 93.27501 | 93.72309 |
| M2 | A16 | 1024 | 3 | 93.29584 | 93.35378 | 93.28815 | 93.34613 |
| M2 | A16 | 2027 | 4 | 93.52081 | 93.27198 | 93.50670 | 93.27783 |
| M2 | B4 | 42 | 0 | 93.76828 | 92.82209 | 93.72373 | 92.85414 |
| M2 | B4 | 256 | 1 | 93.52081 | 92.96524 | 93.54621 | 92.97090 |
| M2 | B4 | 512 | 2 | 93.36333 | 93.96728 | 93.32180 | 93.93338 |
| M2 | B4 | 1024 | 3 | 93.29584 | 93.29243 | 93.29056 | 93.28245 |
| M2 | B4 | 2027 | 4 | 93.49831 | 93.25153 | 93.49604 | 93.25876 |
| M2 | B8 | 42 | 0 | 93.90326 | 92.69939 | 93.85818 | 92.73585 |
| M2 | B8 | 256 | 1 | 93.47582 | 93.10838 | 93.49975 | 93.10289 |
| M2 | B8 | 512 | 2 | 93.36333 | 93.76278 | 93.32413 | 93.72638 |
| M2 | B8 | 1024 | 3 | 93.38583 | 93.37423 | 93.37664 | 93.36561 |
| M2 | B8 | 2027 | 4 | 93.76828 | 93.33333 | 93.76694 | 93.33972 |
| M2 | B12 | 42 | 0 | 93.74578 | 92.57669 | 93.70643 | 92.61084 |
| M2 | B12 | 256 | 1 | 93.56580 | 93.31288 | 93.58373 | 93.30921 |
| M2 | B12 | 512 | 2 | 93.25084 | 93.70143 | 93.20776 | 93.66423 |
| M2 | B12 | 1024 | 3 | 93.38583 | 93.35378 | 93.38237 | 93.34292 |
| M2 | B12 | 2027 | 4 | 93.54331 | 93.29243 | 93.53103 | 93.30096 |
| M2 | B16 | 42 | 0 | 93.72328 | 92.80164 | 93.67901 | 92.83567 |
| M2 | B16 | 256 | 1 | 93.56580 | 93.14928 | 93.59160 | 93.14516 |
| M2 | B16 | 512 | 2 | 93.31834 | 93.76278 | 93.27687 | 93.72833 |
| M2 | B16 | 1024 | 3 | 93.31834 | 93.31288 | 93.31738 | 93.30238 |
| M2 | B16 | 2027 | 4 | 93.72328 | 93.47648 | 93.71838 | 93.48266 |
| M2 | Joint4 | 42 | 0 | 38.89764 | 36.76892 | 34.42171 | 33.31804 |
| M2 | Joint4 | 256 | 1 | 55.27559 | 53.47648 | 53.74812 | 52.01289 |
| M2 | Joint4 | 512 | 2 | 43.98200 | 43.66053 | 40.27323 | 39.88139 |
| M2 | Joint4 | 1024 | 3 | 44.67942 | 44.82618 | 40.54783 | 39.95656 |
| M2 | Joint4 | 2027 | 4 | 29.74128 | 26.74847 | 24.79209 | 22.86082 |
| M2 | Joint8 | 42 | 0 | 93.31834 | 92.74029 | 93.27323 | 92.74595 |
| M2 | Joint8 | 256 | 1 | 93.47582 | 93.10838 | 93.50107 | 93.10904 |
| M2 | Joint8 | 512 | 2 | 93.09336 | 93.53783 | 93.03316 | 93.49078 |
| M2 | Joint8 | 1024 | 3 | 93.31834 | 93.04703 | 93.30514 | 93.03184 |
| M2 | Joint8 | 2027 | 4 | 93.54331 | 93.37423 | 93.52751 | 93.36819 |
| M2 | Joint12 | 42 | 0 | 93.74578 | 92.57669 | 93.70563 | 92.60656 |
| M2 | Joint12 | 256 | 1 | 93.49831 | 93.25153 | 93.52963 | 93.25056 |
| M2 | Joint12 | 512 | 2 | 93.16085 | 93.76278 | 93.11504 | 93.72823 |
| M2 | Joint12 | 1024 | 3 | 93.20585 | 93.37423 | 93.19896 | 93.36344 |
| M2 | Joint12 | 2027 | 4 | 93.49831 | 93.45603 | 93.48915 | 93.46201 |
| M2 | Joint16 | 42 | 0 | 93.67829 | 92.51534 | 93.64043 | 92.54869 |
| M2 | Joint16 | 256 | 1 | 93.54331 | 93.14928 | 93.57031 | 93.15077 |
| M2 | Joint16 | 512 | 2 | 93.31834 | 93.76278 | 93.27472 | 93.72681 |
| M2 | Joint16 | 1024 | 3 | 93.25084 | 93.39468 | 93.24530 | 93.38451 |
| M2 | Joint16 | 2027 | 4 | 93.67829 | 93.33333 | 93.66727 | 93.34181 |
| M4 | W4 | 42 | 0 | 94.70062 | 91.41500 | 94.99870 | 91.62537 |
| M4 | W4 | 256 | 1 | 91.81005 | 92.63658 | 92.30670 | 92.75394 |
| M4 | W4 | 512 | 2 | 95.93944 | 93.21344 | 96.21685 | 93.19450 |
| M4 | W4 | 1024 | 3 | 95.18238 | 92.53478 | 95.41110 | 92.60595 |
| M4 | W4 | 2027 | 4 | 93.53063 | 92.87411 | 93.81061 | 93.00076 |
| M4 | W8 | 42 | 0 | 92.91122 | 90.80421 | 93.19423 | 91.09464 |
| M4 | W8 | 256 | 1 | 90.77770 | 92.16152 | 91.24201 | 92.27547 |
| M4 | W8 | 512 | 2 | 95.73297 | 92.36512 | 95.99430 | 92.41751 |
| M4 | W8 | 1024 | 3 | 93.32416 | 92.43298 | 93.59038 | 92.49649 |
| M4 | W8 | 2027 | 4 | 92.98004 | 92.50085 | 93.23280 | 92.58845 |
| M4 | W12 | 42 | 0 | 93.04886 | 90.46488 | 93.35405 | 90.79834 |
| M4 | W12 | 256 | 1 | 91.05299 | 92.29725 | 91.53049 | 92.41665 |
| M4 | W12 | 512 | 2 | 95.59532 | 92.43298 | 95.86080 | 92.48147 |
| M4 | W12 | 1024 | 3 | 92.98004 | 92.43298 | 93.24683 | 92.49155 |
| M4 | W12 | 2027 | 4 | 93.11769 | 92.53478 | 93.37600 | 92.63508 |
| M4 | W16 | 42 | 0 | 92.98004 | 90.46488 | 93.28286 | 90.78946 |
| M4 | W16 | 256 | 1 | 91.05299 | 92.26332 | 91.53049 | 92.37873 |
| M4 | W16 | 512 | 2 | 95.66414 | 92.50085 | 95.92760 | 92.52780 |
| M4 | W16 | 1024 | 3 | 92.91122 | 92.46692 | 93.18523 | 92.52810 |
| M4 | W16 | 2027 | 4 | 93.39298 | 92.53478 | 93.66043 | 92.63508 |
| M4 | A4 | 42 | 0 | 89.95182 | 87.27520 | 90.65973 | 87.54290 |
| M4 | A4 | 256 | 1 | 91.46593 | 88.39498 | 91.98918 | 88.49717 |
| M4 | A4 | 512 | 2 | 90.57123 | 89.44690 | 91.19001 | 89.55043 |
| M4 | A4 | 1024 | 3 | 89.12595 | 87.44486 | 90.05331 | 87.75840 |
| M4 | A4 | 2027 | 4 | 91.39711 | 88.32711 | 92.16174 | 88.63246 |
| M4 | A8 | 42 | 0 | 92.91122 | 90.60061 | 93.34187 | 90.94165 |
| M4 | A8 | 256 | 1 | 90.70888 | 91.99186 | 91.03322 | 92.08893 |
| M4 | A8 | 512 | 2 | 95.87061 | 92.77231 | 96.11950 | 92.80065 |
| M4 | A8 | 1024 | 3 | 93.73710 | 92.70445 | 94.00523 | 92.77660 |
| M4 | A8 | 2027 | 4 | 93.46180 | 92.67051 | 93.74118 | 92.77199 |
| M4 | A12 | 42 | 0 | 92.98004 | 90.60061 | 93.28286 | 90.92995 |
| M4 | A12 | 256 | 1 | 91.05299 | 92.33118 | 91.53049 | 92.44638 |
| M4 | A12 | 512 | 2 | 95.32003 | 92.73838 | 95.59259 | 92.73404 |
| M4 | A12 | 1024 | 3 | 93.04886 | 92.43298 | 93.31580 | 92.49598 |
| M4 | A12 | 2027 | 4 | 93.25533 | 92.67051 | 93.51854 | 92.76664 |
| M4 | A16 | 42 | 0 | 92.98004 | 90.56668 | 93.28286 | 90.88285 |
| M4 | A16 | 256 | 1 | 91.05299 | 92.29725 | 91.53049 | 92.41665 |
| M4 | A16 | 512 | 2 | 95.25120 | 92.73838 | 95.52528 | 92.73404 |
| M4 | A16 | 1024 | 3 | 92.91122 | 92.46692 | 93.18523 | 92.53252 |
| M4 | A16 | 2027 | 4 | 93.11769 | 92.56871 | 93.37600 | 92.66835 |
| M4 | B4 | 42 | 0 | 93.04886 | 90.19342 | 93.38898 | 90.51833 |
| M4 | B4 | 256 | 1 | 91.05299 | 92.09365 | 91.36195 | 92.20807 |
| M4 | B4 | 512 | 2 | 95.73297 | 92.26332 | 95.99430 | 92.33250 |
| M4 | B4 | 1024 | 3 | 93.59945 | 92.60265 | 93.86297 | 92.64365 |
| M4 | B4 | 2027 | 4 | 92.98004 | 92.60265 | 93.24353 | 92.68263 |
| M4 | B8 | 42 | 0 | 92.98004 | 90.56668 | 93.28286 | 90.89402 |
| M4 | B8 | 256 | 1 | 91.12182 | 92.29725 | 91.60081 | 92.41665 |
| M4 | B8 | 512 | 2 | 95.59532 | 92.19545 | 95.86080 | 92.26785 |
| M4 | B8 | 1024 | 3 | 92.91122 | 92.53478 | 93.17773 | 92.59688 |
| M4 | B8 | 2027 | 4 | 93.53063 | 92.63658 | 93.81169 | 92.73381 |
| M4 | B12 | 42 | 0 | 93.04886 | 90.53275 | 93.35577 | 90.85995 |
| M4 | B12 | 256 | 1 | 91.05299 | 92.29725 | 91.53049 | 92.41665 |
| M4 | B12 | 512 | 2 | 95.25120 | 92.73838 | 95.52528 | 92.73191 |
| M4 | B12 | 1024 | 3 | 92.91122 | 92.46692 | 93.18523 | 92.52810 |
| M4 | B12 | 2027 | 4 | 93.39298 | 92.53478 | 93.66043 | 92.63508 |
| M4 | B16 | 42 | 0 | 93.04886 | 90.60061 | 93.35405 | 90.93013 |
| M4 | B16 | 256 | 1 | 91.05299 | 92.26332 | 91.53049 | 92.37873 |
| M4 | B16 | 512 | 2 | 95.66414 | 92.60265 | 95.92760 | 92.61906 |
| M4 | B16 | 1024 | 3 | 92.91122 | 92.43298 | 93.18523 | 92.49598 |
| M4 | B16 | 2027 | 4 | 93.25533 | 92.56871 | 93.51854 | 92.66905 |
| M4 | Joint4 | 42 | 0 | 88.43772 | 86.39294 | 89.41900 | 86.82653 |
| M4 | Joint4 | 256 | 1 | 88.36889 | 85.71429 | 89.12933 | 85.94867 |
| M4 | Joint4 | 512 | 2 | 91.39711 | 89.65049 | 92.05054 | 89.82573 |
| M4 | Joint4 | 1024 | 3 | 88.78183 | 88.73431 | 89.49113 | 88.94959 |
| M4 | Joint4 | 2027 | 4 | 92.91122 | 88.59857 | 93.40435 | 88.62231 |
| M4 | Joint8 | 42 | 0 | 93.11769 | 90.70241 | 93.54994 | 91.04190 |
| M4 | Joint8 | 256 | 1 | 90.64006 | 92.05972 | 90.96197 | 92.16554 |
| M4 | Joint8 | 512 | 2 | 95.80179 | 93.04377 | 96.05274 | 93.04146 |
| M4 | Joint8 | 1024 | 3 | 93.87474 | 92.67051 | 94.14005 | 92.74883 |
| M4 | Joint8 | 2027 | 4 | 93.53063 | 92.53478 | 93.80171 | 92.63145 |
| M4 | Joint12 | 42 | 0 | 92.98004 | 90.56668 | 93.28286 | 90.89185 |
| M4 | Joint12 | 256 | 1 | 91.12182 | 92.29725 | 91.60081 | 92.41238 |
| M4 | Joint12 | 512 | 2 | 95.59532 | 92.70445 | 95.86080 | 92.69772 |
| M4 | Joint12 | 1024 | 3 | 92.98004 | 92.43298 | 93.25416 | 92.49537 |
| M4 | Joint12 | 2027 | 4 | 93.32416 | 92.67051 | 93.58972 | 92.76664 |
| M4 | Joint16 | 42 | 0 | 92.84240 | 90.56668 | 93.13996 | 90.88482 |
| M4 | Joint16 | 256 | 1 | 91.05299 | 92.26332 | 91.53049 | 92.37873 |
| M4 | Joint16 | 512 | 2 | 95.66414 | 92.73838 | 95.92760 | 92.73316 |
| M4 | Joint16 | 1024 | 3 | 92.98004 | 92.46692 | 93.24683 | 92.53252 |
| M4 | Joint16 | 2027 | 4 | 93.18651 | 92.56871 | 93.44735 | 92.66835 |

## Appendix B — Fault effects by model, profile, role and BER

All cells summarize five seed means. Within each seed, ten trials give a mean over repeated masks. Clean and faulty values are percentages. Loss is clean minus faulty in percentage points, so a negative loss indicates an improvement in the measured fixture. Across-seed and within-seed variation are separately available in the released CSVs.

| Model | Profile | Role | BER | Clean accuracy | Faulty accuracy | Accuracy loss (pp) | Clean Macro-F1 | Faulty Macro-F1 | Macro-F1 loss (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M2 | A12 | A | 0.00001 | 92.08333 ± 1.89228 | 91.66667 ± 1.61038 | 0.41667 ± 0.45405 | 92.09367 ± 1.93093 | 91.71087 ± 1.61718 | 0.38280 ± 0.46989 |
| M2 | A12 | A | 0.0001 | 92.08333 ± 1.89228 | 83.64583 ± 0.83007 | 8.43750 ± 1.82960 | 92.09367 ± 1.93093 | 83.12177 ± 1.26629 | 8.97190 ± 2.14181 |
| M2 | A12 | A | 0.001 | 92.08333 ± 1.89228 | 31.43750 ± 1.87558 | 60.64583 ± 1.32664 | 92.09367 ± 1.93093 | 30.22473 ± 1.87877 | 61.86894 ± 2.16640 |
| M2 | A16 | A | 0.00001 | 92.29167 ± 2.03058 | 90.04167 ± 0.94786 | 2.25000 ± 1.37326 | 92.29971 ± 2.07149 | 90.12119 ± 0.85682 | 2.17852 ± 1.39696 |
| M2 | A16 | A | 0.0001 | 92.29167 ± 2.03058 | 68.47917 ± 2.20307 | 23.81250 ± 3.43640 | 92.29971 ± 2.07149 | 67.37592 ± 2.56956 | 24.92379 ± 3.72004 |
| M2 | A16 | A | 0.001 | 92.29167 ± 2.03058 | 12.14583 ± 1.29812 | 80.14583 ± 2.30418 | 92.29971 ± 2.07149 | 7.31803 ± 1.55175 | 84.98168 ± 2.73367 |
| M2 | A4 | A | 0.00001 | 47.08333 ± 15.12032 | 45.27083 ± 15.59939 | 1.81250 ± 1.54258 | 44.20122 ± 16.61621 | 42.83042 ± 16.75338 | 1.37080 ± 1.42740 |
| M2 | A4 | A | 0.0001 | 47.08333 ± 15.12032 | 33.45833 ± 14.28744 | 13.62500 ± 5.09108 | 44.20122 ± 16.61621 | 32.01216 ± 14.70232 | 12.18905 ± 5.66523 |
| M2 | A4 | A | 0.001 | 47.08333 ± 15.12032 | 13.56250 ± 4.20452 | 33.52083 ± 12.45443 | 44.20122 ± 16.61621 | 9.54917 ± 5.42671 | 34.65204 ± 12.15299 |
| M2 | A8 | A | 0.00001 | 92.70833 ± 1.27578 | 91.93750 ± 1.36732 | 0.77083 ± 0.28144 | 92.66721 ± 1.31831 | 91.93732 ± 1.39149 | 0.72989 ± 0.25135 |
| M2 | A8 | A | 0.0001 | 92.70833 ± 1.27578 | 83.68750 ± 1.83197 | 9.02083 ± 1.27280 | 92.66721 ± 1.31831 | 83.01422 ± 2.28153 | 9.65299 ± 1.87349 |
| M2 | A8 | A | 0.001 | 92.70833 ± 1.27578 | 33.02083 ± 2.68115 | 59.68750 ± 1.98327 | 92.66721 ± 1.31831 | 32.03337 ± 1.44674 | 60.63384 ± 1.20364 |
| M2 | B12 | B | 0.00001 | 92.29167 ± 2.03058 | 92.27083 ± 2.03911 | 0.02083 ± 0.04658 | 92.30780 ± 2.06878 | 92.28725 ± 2.07596 | 0.02055 ± 0.04596 |
| M2 | B12 | B | 0.0001 | 92.29167 ± 2.03058 | 92.25000 ± 1.82158 | 0.04167 ± 0.22822 | 92.30780 ± 2.06878 | 92.27596 ± 1.85338 | 0.03184 ± 0.23149 |
| M2 | B12 | B | 0.001 | 92.29167 ± 2.03058 | 91.22917 ± 1.28931 | 1.06250 ± 1.14204 | 92.30780 ± 2.06878 | 91.25007 ± 1.27299 | 1.05773 ± 1.14642 |
| M2 | B16 | B | 0.00001 | 92.08333 ± 2.16005 | 92.08333 ± 2.16005 | 0.00000 ± 0.00000 | 92.10227 ± 2.18351 | 92.10227 ± 2.18351 | 0.00000 ± 0.00000 |
| M2 | B16 | B | 0.0001 | 92.08333 ± 2.16005 | 92.06250 ± 2.11487 | 0.02083 ± 0.23754 | 92.10227 ± 2.18351 | 92.07866 ± 2.13659 | 0.02361 ± 0.23516 |
| M2 | B16 | B | 0.001 | 92.08333 ± 2.16005 | 90.87500 ± 1.04062 | 1.20833 ± 1.24913 | 92.10227 ± 2.18351 | 90.96527 ± 1.10307 | 1.13700 ± 1.20019 |
| M2 | B4 | B | 0.00001 | 92.29167 ± 1.89228 | 92.29167 ± 1.89228 | 0.00000 ± 0.00000 | 92.36553 ± 1.83246 | 92.36553 ± 1.83246 | 0.00000 ± 0.00000 |
| M2 | B4 | B | 0.0001 | 92.29167 ± 1.89228 | 91.91667 ± 1.71417 | 0.37500 ± 0.78506 | 92.36553 ± 1.83246 | 92.00461 ± 1.66986 | 0.36092 ± 0.73018 |
| M2 | B4 | B | 0.001 | 92.29167 ± 1.89228 | 91.81250 ± 0.91584 | 0.47917 ± 1.03277 | 92.36553 ± 1.83246 | 91.86745 ± 0.87082 | 0.49808 ± 1.01955 |
| M2 | B8 | B | 0.00001 | 92.08333 ± 2.16005 | 92.10417 ± 2.14290 | -0.02083 ± 0.04658 | 92.11029 ± 2.18187 | 92.12961 ± 2.16710 | -0.01932 ± 0.04319 |
| M2 | B8 | B | 0.0001 | 92.08333 ± 2.16005 | 91.77083 ± 1.92919 | 0.31250 ± 0.64213 | 92.11029 ± 2.18187 | 91.76953 ± 1.94869 | 0.34076 ± 0.69156 |
| M2 | B8 | B | 0.001 | 92.08333 ± 2.16005 | 90.75000 ± 1.85668 | 1.33333 ± 1.52632 | 92.11029 ± 2.18187 | 90.80625 ± 1.95773 | 1.30404 ± 1.53708 |
| M2 | Joint12 | A | 0.00001 | 92.50000 ± 1.71163 | 91.81250 ± 1.54082 | 0.68750 ± 0.27163 | 92.52839 ± 1.71861 | 91.87015 ± 1.52528 | 0.65824 ± 0.28595 |
| M2 | Joint12 | A | 0.0001 | 92.50000 ± 1.71163 | 83.39583 ± 1.07902 | 9.10417 ± 1.72521 | 92.52839 ± 1.71861 | 82.76005 ± 1.44786 | 9.76833 ± 2.17158 |
| M2 | Joint12 | A | 0.001 | 92.50000 ± 1.71163 | 31.83333 ± 1.59276 | 60.66667 ± 1.14489 | 92.52839 ± 1.71861 | 30.74220 ± 1.73978 | 61.78618 ± 2.43221 |
| M2 | Joint12 | B | 0.00001 | 92.50000 ± 1.71163 | 92.47917 ± 1.72489 | 0.02083 ± 0.04658 | 92.52839 ± 1.71861 | 92.50703 ± 1.73102 | 0.02136 ± 0.04777 |
| M2 | Joint12 | B | 0.0001 | 92.50000 ± 1.71163 | 92.47917 ± 1.63943 | 0.02083 ± 0.20037 | 92.52839 ± 1.71861 | 92.51303 ± 1.63372 | 0.01535 ± 0.20963 |
| M2 | Joint12 | B | 0.001 | 92.50000 ± 1.71163 | 91.39583 ± 1.42750 | 1.10417 ± 0.84497 | 92.52839 ± 1.71861 | 91.41248 ± 1.39268 | 1.11590 ± 0.84447 |
| M2 | Joint12 | W | 0.00001 | 92.50000 ± 1.71163 | 92.35417 ± 1.72992 | 0.14583 ± 0.17430 | 92.52839 ± 1.71861 | 92.38651 ± 1.74237 | 0.14188 ± 0.17544 |
| M2 | Joint12 | W | 0.0001 | 92.50000 ± 1.71163 | 92.37500 ± 1.59072 | 0.12500 ± 0.21348 | 92.52839 ± 1.71861 | 92.40535 ± 1.59671 | 0.12303 ± 0.23021 |
| M2 | Joint12 | W | 0.001 | 92.50000 ± 1.71163 | 89.79167 ± 0.91998 | 2.70833 ± 0.94900 | 92.52839 ± 1.71861 | 89.80725 ± 0.96334 | 2.72113 ± 0.91510 |
| M2 | Joint16 | A | 0.00001 | 92.29167 ± 2.03058 | 89.89583 ± 0.97717 | 2.39583 ± 1.32991 | 92.30780 ± 2.06878 | 89.99325 ± 0.88418 | 2.31455 ± 1.35165 |
| M2 | Joint16 | A | 0.0001 | 92.29167 ± 2.03058 | 68.45833 ± 2.25996 | 23.83333 ± 3.59895 | 92.30780 ± 2.06878 | 67.31695 ± 2.69259 | 24.99085 ± 3.93133 |
| M2 | Joint16 | A | 0.001 | 92.29167 ± 2.03058 | 12.14583 ± 1.48159 | 80.14583 ± 2.38971 | 92.30780 ± 2.06878 | 7.34919 ± 1.69354 | 84.95861 ± 2.74544 |
| M2 | Joint16 | B | 0.00001 | 92.29167 ± 2.03058 | 92.29167 ± 2.03058 | 0.00000 ± 0.00000 | 92.30780 ± 2.06878 | 92.30780 ± 2.06878 | 0.00000 ± 0.00000 |
| M2 | Joint16 | B | 0.0001 | 92.29167 ± 2.03058 | 92.29167 ± 1.98191 | -0.00000 ± 0.14731 | 92.30780 ± 2.06878 | 92.31018 ± 2.01166 | -0.00238 ± 0.14801 |
| M2 | Joint16 | B | 0.001 | 92.29167 ± 2.03058 | 91.04167 ± 1.07499 | 1.25000 ± 1.02328 | 92.30780 ± 2.06878 | 91.14207 ± 1.15820 | 1.16573 ± 0.95711 |
| M2 | Joint16 | W | 0.00001 | 92.29167 ± 2.03058 | 92.41667 ± 1.85668 | -0.12500 ± 0.24869 | 92.30780 ± 2.06878 | 92.43994 ± 1.87871 | -0.13214 ± 0.26384 |
| M2 | Joint16 | W | 0.0001 | 92.29167 ± 2.03058 | 92.00000 ± 1.64603 | 0.29167 ± 0.63959 | 92.30780 ± 2.06878 | 92.02936 ± 1.65540 | 0.27844 ± 0.65878 |
| M2 | Joint16 | W | 0.001 | 92.29167 ± 2.03058 | 89.93750 ± 0.84175 | 2.35417 ± 1.68383 | 92.30780 ± 2.06878 | 89.96073 ± 0.87748 | 2.34707 ± 1.57826 |
| M2 | Joint4 | A | 0.00001 | 40.20833 ± 8.28764 | 36.93750 ± 9.07435 | 3.27083 ± 1.78244 | 36.11205 ± 9.37770 | 33.79861 ± 9.98146 | 2.31344 ± 1.54447 |
| M2 | Joint4 | A | 0.0001 | 40.20833 ± 8.28764 | 23.83333 ± 8.40768 | 16.37500 ± 5.78261 | 36.11205 ± 9.37770 | 21.46278 ± 8.81216 | 14.64927 ± 6.28721 |
| M2 | Joint4 | A | 0.001 | 40.20833 ± 8.28764 | 10.81250 ± 3.12622 | 29.39583 ± 9.10949 | 36.11205 ± 9.37770 | 6.56280 ± 3.93624 | 29.54925 ± 10.26154 |
| M2 | Joint4 | B | 0.00001 | 40.20833 ± 8.28764 | 40.20833 ± 8.28764 | 0.00000 ± 0.00000 | 36.11205 ± 9.37770 | 36.11205 ± 9.37770 | 0.00000 ± 0.00000 |
| M2 | Joint4 | B | 0.0001 | 40.20833 ± 8.28764 | 40.14583 ± 8.32408 | 0.06250 ± 0.13975 | 36.11205 ± 9.37770 | 36.05636 ± 9.41396 | 0.05569 ± 0.12453 |
| M2 | Joint4 | B | 0.001 | 40.20833 ± 8.28764 | 40.04167 ± 8.30745 | 0.16667 ± 0.11877 | 36.11205 ± 9.37770 | 35.93980 ± 9.37788 | 0.17225 ± 0.18231 |
| M2 | Joint4 | W | 0.00001 | 40.20833 ± 8.28764 | 39.81250 ± 7.81368 | 0.39583 ± 0.92995 | 36.11205 ± 9.37770 | 35.86558 ± 8.93604 | 0.24647 ± 0.77948 |
| M2 | Joint4 | W | 0.0001 | 40.20833 ± 8.28764 | 39.35417 ± 8.63434 | 0.85417 ± 1.73587 | 36.11205 ± 9.37770 | 35.18622 ± 10.22194 | 0.92583 ± 2.21783 |
| M2 | Joint4 | W | 0.001 | 40.20833 ± 8.28764 | 36.95833 ± 7.69756 | 3.25000 ± 0.71943 | 36.11205 ± 9.37770 | 32.12080 ± 8.97247 | 3.99125 ± 0.48558 |
| M2 | Joint8 | A | 0.00001 | 91.87500 ± 1.86339 | 91.25000 ± 1.72427 | 0.62500 ± 0.56095 | 91.87956 ± 1.87903 | 91.27444 ± 1.72964 | 0.60512 ± 0.57210 |
| M2 | Joint8 | A | 0.0001 | 91.87500 ± 1.86339 | 83.64583 ± 1.59684 | 8.22917 ± 1.04167 | 91.87956 ± 1.87903 | 82.98430 ± 2.01906 | 8.89526 ± 1.60879 |
| M2 | Joint8 | A | 0.001 | 91.87500 ± 1.86339 | 32.85417 ± 2.49631 | 59.02083 ± 1.61811 | 91.87956 ± 1.87903 | 31.83837 ± 1.05260 | 60.04119 ± 1.12247 |
| M2 | Joint8 | B | 0.00001 | 91.87500 ± 1.86339 | 91.87500 ± 1.86339 | 0.00000 ± 0.00000 | 91.87956 ± 1.87903 | 91.87913 ± 1.87907 | 0.00043 ± 0.00096 |
| M2 | Joint8 | B | 0.0001 | 91.87500 ± 1.86339 | 91.62500 ± 1.79306 | 0.25000 ± 0.56385 | 91.87956 ± 1.87903 | 91.61044 ± 1.81640 | 0.26912 ± 0.59594 |
| M2 | Joint8 | B | 0.001 | 91.87500 ± 1.86339 | 91.00000 ± 1.71891 | 0.87500 ± 0.96206 | 91.87956 ± 1.87903 | 91.02666 ± 1.75418 | 0.85290 ± 0.91250 |
| M2 | Joint8 | W | 0.00001 | 91.87500 ± 1.86339 | 91.93750 ± 1.74708 | -0.06250 ± 0.39391 | 91.87956 ± 1.87903 | 91.94778 ± 1.75202 | -0.06822 ± 0.41215 |
| M2 | Joint8 | W | 0.0001 | 91.87500 ± 1.86339 | 92.10417 ± 1.50123 | -0.22917 ± 0.92409 | 91.87956 ± 1.87903 | 92.11011 ± 1.51861 | -0.23055 ± 0.94356 |
| M2 | Joint8 | W | 0.001 | 91.87500 ± 1.86339 | 90.35417 ± 0.75332 | 1.52083 ± 1.41414 | 91.87956 ± 1.87903 | 90.33404 ± 0.85543 | 1.54552 ± 1.46768 |
| M2 | W12 | W | 0.00001 | 92.50000 ± 1.71163 | 92.43750 ± 1.59446 | 0.06250 ± 0.15798 | 92.55540 ± 1.67274 | 92.49887 ± 1.56247 | 0.05653 ± 0.15329 |
| M2 | W12 | W | 0.0001 | 92.50000 ± 1.71163 | 92.06250 ± 1.60430 | 0.43750 ± 0.44439 | 92.55540 ± 1.67274 | 92.10329 ± 1.58735 | 0.45211 ± 0.45149 |
| M2 | W12 | W | 0.001 | 92.50000 ± 1.71163 | 89.77083 ± 0.81156 | 2.72917 ± 0.99750 | 92.55540 ± 1.67274 | 89.78982 ± 0.86954 | 2.76558 ± 0.92439 |
| M2 | W16 | W | 0.00001 | 92.29167 ± 2.03058 | 92.39583 ± 1.82960 | -0.10417 ± 0.38273 | 92.30773 ± 2.06880 | 92.41394 ± 1.85312 | -0.10621 ± 0.38917 |
| M2 | W16 | W | 0.0001 | 92.29167 ± 2.03058 | 91.91667 ± 1.73462 | 0.37500 ± 0.68545 | 92.30773 ± 2.06880 | 91.95315 ± 1.74627 | 0.35459 ± 0.70030 |
| M2 | W16 | W | 0.001 | 92.29167 ± 2.03058 | 89.97917 ± 0.98931 | 2.31250 ± 1.68673 | 92.30773 ± 2.06880 | 89.99348 ± 1.03148 | 2.31426 ± 1.56968 |
| M2 | W4 | W | 0.00001 | 83.54167 ± 2.25828 | 83.58333 ± 2.29711 | -0.04167 ± 0.18923 | 83.64150 ± 1.78141 | 83.67287 ± 1.82275 | -0.03137 ± 0.18288 |
| M2 | W4 | W | 0.0001 | 83.54167 ± 2.25828 | 83.25000 ± 2.04841 | 0.29167 ± 1.22235 | 83.64150 ± 1.78141 | 83.27075 ± 1.60434 | 0.37075 ± 1.34404 |
| M2 | W4 | W | 0.001 | 83.54167 ± 2.25828 | 81.25000 ± 2.64960 | 2.29167 ± 1.12673 | 83.64150 ± 1.78141 | 81.04044 ± 2.33416 | 2.60106 ± 1.35655 |
| M2 | W8 | W | 0.00001 | 92.29167 ± 2.03058 | 92.22917 ± 2.00720 | 0.06250 ± 0.15798 | 92.31583 ± 2.06605 | 92.25210 ± 2.03960 | 0.06372 ± 0.15907 |
| M2 | W8 | W | 0.0001 | 92.29167 ± 2.03058 | 92.08333 ± 1.62045 | 0.20833 ± 0.48858 | 92.31583 ± 2.06605 | 92.11538 ± 1.64304 | 0.20045 ± 0.50349 |
| M2 | W8 | W | 0.001 | 92.29167 ± 2.03058 | 90.18750 ± 0.77392 | 2.10417 ± 1.51740 | 92.31583 ± 2.06605 | 90.17664 ± 0.83833 | 2.13918 ± 1.53100 |
| M4 | A12 | A | 0.00001 | 95.41667 ± 2.39810 | 95.45833 ± 2.30653 | -0.04167 ± 0.26146 | 94.66617 ± 2.18617 | 94.68904 ± 2.02016 | -0.02287 ± 0.29462 |
| M4 | A12 | A | 0.0001 | 95.41667 ± 2.39810 | 95.52083 ± 2.26667 | -0.10417 ± 0.72544 | 94.66617 ± 2.18617 | 94.75546 ± 1.87629 | -0.08929 ± 0.88713 |
| M4 | A12 | A | 0.001 | 95.41667 ± 2.39810 | 94.33333 ± 2.46349 | 1.08333 ± 1.05871 | 94.66617 ± 2.18617 | 93.15040 ± 2.00390 | 1.51577 ± 1.33302 |
| M4 | A16 | A | 0.00001 | 95.20833 ± 2.16005 | 95.35417 ± 2.22878 | -0.14583 ± 0.13975 | 94.38810 ± 1.80564 | 94.56094 ± 1.89020 | -0.17283 ± 0.18961 |
| M4 | A16 | A | 0.0001 | 95.20833 ± 2.16005 | 95.33333 ± 1.97010 | -0.12500 ± 0.51770 | 94.38810 ± 1.80564 | 94.50099 ± 1.48408 | -0.11289 ± 0.57870 |
| M4 | A16 | A | 0.001 | 95.20833 ± 2.16005 | 91.93750 ± 1.71891 | 3.27083 ± 1.24696 | 94.38810 ± 1.80564 | 89.87957 ± 1.15089 | 4.50853 ± 1.49724 |
| M4 | A4 | A | 0.00001 | 94.16667 ± 0.57054 | 94.04167 ± 0.50173 | 0.12500 ± 0.11411 | 93.19767 ± 0.67307 | 93.06822 ± 0.63882 | 0.12945 ± 0.07699 |
| M4 | A4 | A | 0.0001 | 94.16667 ± 0.57054 | 93.37500 ± 0.27163 | 0.79167 ± 0.34233 | 93.19767 ± 0.67307 | 92.27888 ± 0.37364 | 0.91879 ± 0.46645 |
| M4 | A4 | A | 0.001 | 94.16667 ± 0.57054 | 91.22917 ± 0.98381 | 2.93750 ± 1.46279 | 93.19767 ± 0.67307 | 88.65694 ± 1.32322 | 4.54074 ± 1.84299 |
| M4 | A8 | A | 0.00001 | 95.41667 ± 2.16005 | 95.50000 ± 2.19666 | -0.08333 ± 0.13582 | 94.56558 ± 1.75850 | 94.68190 ± 1.79579 | -0.11632 ± 0.19205 |
| M4 | A8 | A | 0.0001 | 95.41667 ± 2.16005 | 95.77083 ± 2.12025 | -0.35417 ± 0.05705 | 94.56558 ± 1.75850 | 95.08568 ± 1.72381 | -0.52010 ± 0.08896 |
| M4 | A8 | A | 0.001 | 95.41667 ± 2.16005 | 94.31250 ± 1.64801 | 1.10417 ± 0.58278 | 94.56558 ± 1.75850 | 93.24546 ± 1.09586 | 1.32012 ± 0.73594 |
| M4 | B12 | B | 0.00001 | 95.20833 ± 2.16005 | 95.20833 ± 2.16005 | 0.00000 ± 0.00000 | 94.38810 ± 1.80564 | 94.38810 ± 1.80564 | 0.00000 ± 0.00000 |
| M4 | B12 | B | 0.0001 | 95.20833 ± 2.16005 | 95.20833 ± 2.16005 | 0.00000 ± 0.00000 | 94.38810 ± 1.80564 | 94.38810 ± 1.80564 | 0.00000 ± 0.00000 |
| M4 | B12 | B | 0.001 | 95.20833 ± 2.16005 | 95.45833 ± 2.38971 | -0.25000 ± 0.23981 | 94.38810 ± 1.80564 | 94.71909 ± 2.10269 | -0.33099 ± 0.30334 |
| M4 | B16 | B | 0.00001 | 95.41667 ± 2.39810 | 95.41667 ± 2.39810 | 0.00000 ± 0.00000 | 94.66617 ± 2.18617 | 94.66617 ± 2.18617 | 0.00000 ± 0.00000 |
| M4 | B16 | B | 0.0001 | 95.41667 ± 2.39810 | 95.39583 ± 2.37125 | 0.02083 ± 0.04658 | 94.66617 ± 2.18617 | 94.63836 ± 2.14305 | 0.02781 ± 0.06218 |
| M4 | B16 | B | 0.001 | 95.41667 ± 2.39810 | 95.52083 ± 2.19616 | -0.10417 ± 0.51560 | 94.66617 ± 2.18617 | 94.77933 ± 1.81515 | -0.11316 ± 0.65390 |
| M4 | B4 | B | 0.00001 | 95.41667 ± 1.74304 | 95.41667 ± 1.74304 | 0.00000 ± 0.00000 | 94.65173 ± 1.35748 | 94.65173 ± 1.35748 | 0.00000 ± 0.00000 |
| M4 | B4 | B | 0.0001 | 95.41667 ± 1.74304 | 95.45833 ± 1.72835 | -0.04167 ± 0.11877 | 94.65173 ± 1.35748 | 94.69729 ± 1.31939 | -0.04556 ± 0.14708 |
| M4 | B4 | B | 0.001 | 95.41667 ± 1.74304 | 95.41667 ± 1.62880 | 0.00000 ± 0.22097 | 94.65173 ± 1.35748 | 94.65499 ± 1.22245 | -0.00326 ± 0.31627 |
| M4 | B8 | B | 0.00001 | 95.20833 ± 2.16005 | 95.20833 ± 2.16005 | 0.00000 ± 0.00000 | 94.38810 ± 1.80564 | 94.38810 ± 1.80564 | 0.00000 ± 0.00000 |
| M4 | B8 | B | 0.0001 | 95.20833 ± 2.16005 | 95.25000 ± 2.17581 | -0.04167 ± 0.05705 | 94.38810 ± 1.80564 | 94.43366 ± 1.82900 | -0.04556 ± 0.06486 |
| M4 | B8 | B | 0.001 | 95.20833 ± 2.16005 | 95.50000 ± 2.24672 | -0.29167 ± 0.18634 | 94.38810 ± 1.80564 | 94.74342 ± 1.93689 | -0.35531 ± 0.21493 |
| M4 | Joint12 | A | 0.00001 | 95.20833 ± 2.16005 | 95.35417 ± 2.19443 | -0.14583 ± 0.17430 | 94.38810 ± 1.80564 | 94.55001 ± 1.83789 | -0.16191 ± 0.17471 |
| M4 | Joint12 | A | 0.0001 | 95.20833 ± 2.16005 | 95.50000 ± 2.24672 | -0.29167 ± 0.60020 | 94.38810 ± 1.80564 | 94.72765 ± 1.84336 | -0.33955 ± 0.72275 |
| M4 | Joint12 | A | 0.001 | 95.20833 ± 2.16005 | 94.37500 ± 2.48804 | 0.83333 ± 0.74024 | 94.38810 ± 1.80564 | 93.22709 ± 2.04018 | 1.16101 ± 0.86873 |
| M4 | Joint12 | B | 0.00001 | 95.20833 ± 2.16005 | 95.20833 ± 2.16005 | 0.00000 ± 0.00000 | 94.38810 ± 1.80564 | 94.38810 ± 1.80564 | 0.00000 ± 0.00000 |
| M4 | Joint12 | B | 0.0001 | 95.20833 ± 2.16005 | 95.20833 ± 2.16005 | 0.00000 ± 0.00000 | 94.38810 ± 1.80564 | 94.38810 ± 1.80564 | 0.00000 ± 0.00000 |
| M4 | Joint12 | B | 0.001 | 95.20833 ± 2.16005 | 95.45833 ± 2.38971 | -0.25000 ± 0.23981 | 94.38810 ± 1.80564 | 94.71909 ± 2.10269 | -0.33099 ± 0.30334 |
| M4 | Joint12 | W | 0.00001 | 95.20833 ± 2.16005 | 95.22917 ± 2.15678 | -0.02083 ± 0.08715 | 94.38810 ± 1.80564 | 94.40415 ± 1.79800 | -0.01605 ± 0.10918 |
| M4 | Joint12 | W | 0.0001 | 95.20833 ± 2.16005 | 95.47917 ± 2.27694 | -0.27083 ± 0.20306 | 94.38810 ± 1.80564 | 94.72409 ± 1.95058 | -0.33599 ± 0.23306 |
| M4 | Joint12 | W | 0.001 | 95.20833 ± 2.16005 | 95.02083 ± 1.95767 | 0.18750 ± 0.77392 | 94.38810 ± 1.80564 | 94.30253 ± 1.62512 | 0.08558 ± 0.80907 |
| M4 | Joint16 | A | 0.00001 | 95.20833 ± 2.16005 | 95.33333 ± 2.20774 | -0.12500 ± 0.11411 | 94.38810 ± 1.80564 | 94.53313 ± 1.85648 | -0.14503 ± 0.15112 |
| M4 | Joint16 | A | 0.0001 | 95.20833 ± 2.16005 | 95.33333 ± 1.97010 | -0.12500 ± 0.51770 | 94.38810 ± 1.80564 | 94.50296 ± 1.48617 | -0.11486 ± 0.57712 |
| M4 | Joint16 | A | 0.001 | 95.20833 ± 2.16005 | 92.00000 ± 1.74522 | 3.20833 ± 1.17713 | 94.38810 ± 1.80564 | 89.91195 ± 1.17101 | 4.47616 ± 1.44873 |
| M4 | Joint16 | B | 0.00001 | 95.20833 ± 2.16005 | 95.20833 ± 2.16005 | 0.00000 ± 0.00000 | 94.38810 ± 1.80564 | 94.38810 ± 1.80564 | 0.00000 ± 0.00000 |
| M4 | Joint16 | B | 0.0001 | 95.20833 ± 2.16005 | 95.20833 ± 2.16005 | 0.00000 ± 0.00000 | 94.38810 ± 1.80564 | 94.38810 ± 1.80564 | 0.00000 ± 0.00000 |
| M4 | Joint16 | B | 0.001 | 95.20833 ± 2.16005 | 95.43750 ± 2.09035 | -0.22917 ± 0.46234 | 94.38810 ± 1.80564 | 94.64546 ± 1.63533 | -0.25735 ± 0.53776 |
| M4 | Joint16 | W | 0.00001 | 95.20833 ± 2.16005 | 95.22917 ± 2.24430 | -0.02083 ± 0.11411 | 94.38810 ± 1.80564 | 94.41421 ± 1.92569 | -0.02611 ± 0.15466 |
| M4 | Joint16 | W | 0.0001 | 95.20833 ± 2.16005 | 95.37500 ± 2.21535 | -0.16667 ± 0.18923 | 94.38810 ± 1.80564 | 94.57997 ± 1.86867 | -0.19187 ± 0.21298 |
| M4 | Joint16 | W | 0.001 | 95.20833 ± 2.16005 | 95.41667 ± 2.22561 | -0.20833 ± 0.71032 | 94.38810 ± 1.80564 | 94.71620 ± 1.92621 | -0.32810 ± 0.87877 |
| M4 | Joint4 | A | 0.00001 | 93.33333 ± 2.71633 | 93.31250 ± 2.65308 | 0.02083 ± 0.08715 | 92.39742 ± 2.80771 | 92.34905 ± 2.74510 | 0.04837 ± 0.10652 |
| M4 | Joint4 | A | 0.0001 | 93.33333 ± 2.71633 | 93.02083 ± 2.66390 | 0.31250 ± 0.38976 | 92.39742 ± 2.80771 | 91.94539 ± 2.76438 | 0.45203 ± 0.49854 |
| M4 | Joint4 | A | 0.001 | 93.33333 ± 2.71633 | 90.45833 ± 1.27917 | 2.87500 ± 2.51256 | 92.39742 ± 2.80771 | 87.78867 ± 1.77852 | 4.60875 ± 2.84857 |
| M4 | Joint4 | B | 0.00001 | 93.33333 ± 2.71633 | 93.33333 ± 2.71633 | 0.00000 ± 0.00000 | 92.39742 ± 2.80771 | 92.39742 ± 2.80771 | 0.00000 ± 0.00000 |
| M4 | Joint4 | B | 0.0001 | 93.33333 ± 2.71633 | 93.33333 ± 2.71633 | 0.00000 ± 0.00000 | 92.39742 ± 2.80771 | 92.39742 ± 2.80771 | 0.00000 ± 0.00000 |
| M4 | Joint4 | B | 0.001 | 93.33333 ± 2.71633 | 93.31250 ± 2.29805 | 0.02083 ± 0.45045 | 92.39742 ± 2.80771 | 92.38212 ± 2.40446 | 0.01530 ± 0.42804 |
| M4 | Joint4 | W | 0.00001 | 93.33333 ± 2.71633 | 93.29167 ± 2.74870 | 0.04167 ± 0.05705 | 92.39742 ± 2.80771 | 92.35681 ± 2.85012 | 0.04061 ± 0.05703 |
| M4 | Joint4 | W | 0.0001 | 93.33333 ± 2.71633 | 93.12500 ± 2.54197 | 0.20833 ± 0.33754 | 92.39742 ± 2.80771 | 92.04644 ± 2.67744 | 0.35098 ± 0.45186 |
| M4 | Joint4 | W | 0.001 | 93.33333 ± 2.71633 | 92.52083 ± 2.38494 | 0.81250 ± 0.54327 | 92.39742 ± 2.80771 | 91.30349 ± 2.43716 | 1.09393 ± 0.63733 |
| M4 | Joint8 | A | 0.00001 | 95.41667 ± 2.16005 | 95.54167 ± 2.11743 | -0.12500 ± 0.11411 | 94.56558 ± 1.75850 | 94.73293 ± 1.71397 | -0.16735 ± 0.15317 |
| M4 | Joint8 | A | 0.0001 | 95.41667 ± 2.16005 | 95.72917 ± 2.06239 | -0.31250 ± 0.14731 | 94.56558 ± 1.75850 | 95.02591 ± 1.67672 | -0.46033 ± 0.17576 |
| M4 | Joint8 | A | 0.001 | 95.41667 ± 2.16005 | 94.04167 ± 1.72332 | 1.37500 ± 0.84433 | 94.56558 ± 1.75850 | 93.01401 ± 1.15192 | 1.55157 ± 0.73792 |
| M4 | Joint8 | B | 0.00001 | 95.41667 ± 2.16005 | 95.41667 ± 2.16005 | 0.00000 ± 0.00000 | 94.56558 ± 1.75850 | 94.56558 ± 1.75850 | 0.00000 ± 0.00000 |
| M4 | Joint8 | B | 0.0001 | 95.41667 ± 2.16005 | 95.43750 ± 2.17806 | -0.02083 ± 0.04658 | 94.56558 ± 1.75850 | 94.59339 ± 1.78804 | -0.02781 ± 0.06218 |
| M4 | Joint8 | B | 0.001 | 95.41667 ± 2.16005 | 95.56250 ± 2.18576 | -0.14583 ± 0.11877 | 94.56558 ± 1.75850 | 94.76529 ± 1.80989 | -0.19971 ± 0.17682 |
| M4 | Joint8 | W | 0.00001 | 95.41667 ± 2.16005 | 95.41667 ± 2.17382 | 0.00000 ± 0.07366 | 94.56558 ± 1.75850 | 94.57564 ± 1.78912 | -0.01006 ± 0.08170 |
| M4 | Joint8 | W | 0.0001 | 95.41667 ± 2.16005 | 95.58333 ± 1.99228 | -0.16667 ± 0.22822 | 94.56558 ± 1.75850 | 94.79949 ± 1.59161 | -0.23391 ± 0.25367 |
| M4 | Joint8 | W | 0.001 | 95.41667 ± 2.16005 | 95.43750 ± 2.19789 | -0.02083 ± 0.86024 | 94.56558 ± 1.75850 | 94.83728 ± 1.86566 | -0.27170 ± 0.61286 |
| M4 | W12 | W | 0.00001 | 95.20833 ± 2.16005 | 95.18750 ± 2.14037 | 0.02083 ± 0.04658 | 94.38810 ± 1.80564 | 94.35860 ± 1.77328 | 0.02950 ± 0.06597 |
| M4 | W12 | W | 0.0001 | 95.20833 ± 2.16005 | 95.39583 ± 2.24188 | -0.18750 ± 0.11411 | 94.38810 ± 1.80564 | 94.63298 ± 1.89995 | -0.24488 ± 0.14397 |
| M4 | W12 | W | 0.001 | 95.20833 ± 2.16005 | 94.95833 ± 1.97999 | 0.25000 ± 0.67748 | 94.38810 ± 1.80564 | 94.23827 ± 1.64471 | 0.14983 ± 0.69663 |
| M4 | W16 | W | 0.00001 | 95.41667 ± 2.39810 | 95.43750 ± 2.47207 | -0.02083 ± 0.11411 | 94.66617 ± 2.18617 | 94.69228 ± 2.28235 | -0.02611 ± 0.15466 |
| M4 | W16 | W | 0.0001 | 95.41667 ± 2.39810 | 95.35417 ± 2.24334 | 0.06250 ± 0.32609 | 94.66617 ± 2.18617 | 94.57228 ± 1.91809 | 0.09389 ± 0.42682 |
| M4 | W16 | W | 0.001 | 95.41667 ± 2.39810 | 95.39583 ± 2.20282 | 0.02083 ± 0.76688 | 94.66617 ± 2.18617 | 94.70115 ± 1.90568 | -0.03498 ± 0.91746 |
| M4 | W4 | W | 0.00001 | 97.50000 ± 0.57054 | 97.50000 ± 0.57054 | 0.00000 ± 0.00000 | 96.85127 ± 0.76152 | 96.85127 ± 0.76152 | 0.00000 ± 0.00000 |
| M4 | W4 | W | 0.0001 | 97.50000 ± 0.57054 | 97.29167 ± 0.48858 | 0.20833 ± 0.14731 | 96.85127 ± 0.76152 | 96.57749 ± 0.66097 | 0.27379 ± 0.18036 |
| M4 | W4 | W | 0.001 | 97.50000 ± 0.57054 | 96.70833 ± 0.59201 | 0.79167 ± 0.30010 | 96.85127 ± 0.76152 | 95.93564 ± 0.75731 | 0.91563 ± 0.38040 |
| M4 | W8 | W | 0.00001 | 95.62500 ± 2.37537 | 95.54167 ± 2.27432 | 0.08333 ± 0.24869 | 94.84365 ± 2.11848 | 94.73243 ± 1.94643 | 0.11123 ± 0.33194 |
| M4 | W8 | W | 0.0001 | 95.62500 ± 2.37537 | 95.43750 ± 2.25275 | 0.18750 ± 0.26963 | 94.84365 ± 2.11848 | 94.59666 ± 1.89514 | 0.24699 ± 0.38193 |
| M4 | W8 | W | 0.001 | 95.62500 ± 2.37537 | 95.58333 ± 2.14821 | 0.04167 ± 0.43326 | 94.84365 ± 2.11848 | 94.85025 ± 1.74622 | -0.00660 ± 0.57783 |

## Evidence for the tables

The FP32 and QAT summaries use the verified aggregates. The QAT appendix uses the saved epoch-50 metrics, and the fault appendix uses the full five-seed summary. [FP32 per-seed metrics](fp32-per-seed.csv) · [FP32 summary](fp32-summary.csv) · [QAT summary](qat-summary.csv) · [Fault summary](fault-summary.csv) · [Release manifest](SHA256SUMS.txt)
