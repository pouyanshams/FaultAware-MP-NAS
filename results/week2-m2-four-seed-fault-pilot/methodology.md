# Provisional four-seed M2 Week 2 software fault extension

| Dimension | Frozen experimental choice |
|---|---|
| Checkpoints | Epoch 50 M2, QAT→FP32 seed 256→1, 512→2, 1024→3. All 16 profiles per seed |
| Profiles | W4/W8/W12/W16, A4/A8/A12/A16, B4/B8/B12/B16, Joint4/Joint8/Joint12/Joint16 |
| Roles | 12 single-role configurations plus 4×3 Joint role combinations per seed. Fault one role per trial |
| Faults | Existing FM2 transient activation XOR per sample and FM3 persistent W or B XOR per trial. Apply on the logical grid before decode |
| Locations | Existing named quantizer sites, slot 0, C-order tensor index. FP32 pass-through, accumulator, scale and zero-point bits are excluded |
| Positions | All b low-order two's-complement positions, 0 to b−1 inclusive, with b−1 the sign bit. The most-negative pattern reached by a flip is decoded unchanged |
| BER and repetitions | 1e-5, 1e-4, 1e-3. Ten masks per condition, indexed 0–9 |
| RNG | Original Trial(QAT seed, index, mode, canonical BER) and existing stream keyed by site and role. FM2 additionally keyed by validation ID. Keep the stream coupled across compatible profiles as in seed 42 |
| Dataset | The exact same ordered 96 class-stratified M2 validation utterances and source cache as seed 42. Each of the 12 classes contributes eight utterances |
| Size | 24 role/profile combinations × 3 rates × 10 repetitions × 3 new seeds = 2,160 scored trials and 207,360 planned sample-trials |
| Guard checks | Hash/receipt verification for all 48 final checkpoints, frozen validation-cache and subset identity, independent clean reference, exact zero-mask and clean restoration, deterministic mask replay, and a seed-42 comparison against archived trial metrics and flip counts |
| Runtime | Local CPU, 1 intra-op thread and 1 OpenBLAS thread. Bounded preflight: 15 scored trials counted once, about 919 MiB peak RSS, no checked errors, roughly 26 min projected run time against a 45 min gate |

The per-trial audit logs faults by named layer and bit position. The intervention changes multiple positions at once; a recorded location is exposure evidence and cannot isolate a causal performance effect. The M2 seed-42 methodology, frozen reference, source data and checkpoints remain unchanged. The bit counts are independently recounted from actual XORs. The four-seed estimates average trial means within each seed before aggregating and use n−1 for sample SD and pointwise two-sided 95% Student t intervals. Finite reconstruction or arithmetic errors stop the affected prediction path, producing a checked-error trial with all 96 predictions unavailable. Unexpected integrity failures stop execution. The original D6 integer campaign is a separate methodology and its outcomes are excluded from these aggregates.

Each mask is identified by the training seed, trial index, FM2 or FM3 mode and canonical BER. SHA-256 derives deterministic PCG64 streams from those fields and the layer, tensor role, slot and, for FM2, sample ID. Persisted trial digests identify the RNG inputs. Bias and weight flips are drawn once per trial and shared across the fixture. The archived frontend decision retains the strict feature tolerance failure and the accepted practical validation deviation. This extension uses the already verified retained validation features. The clean comparator is the matching fault-free QAT checkpoint on those features. FP32 initializers provide provenance and are outside the fault trials.

The reference reconstructs logical codes to floating-point operands for inference. Its checks and the observed quality changes characterize software perturbations on this fixture. The experiment provides no evidence about physical layout, native integer overflow, device fault rates or hardware parity.

[Historical fault accounting](../week2-m2-m4-technical-closure/fault-injection-analysis.md) · [Quantized representation](../week2-m2-m4-technical-closure/quantized-representation-specification.md)
