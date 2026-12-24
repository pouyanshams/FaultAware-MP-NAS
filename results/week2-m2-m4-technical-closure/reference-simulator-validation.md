# Reference validation

The full validation rows recompute agreement and metric errors from saved host predictions. The new seed-42 fixture independently checks correct logical XOR, deterministic replay, absence of mutation and bit-exact equality between zero-mask and clean **reference** inference. That equality is an adapter invariant.

| Model | QAT checkpoints | Strict D2 pass | Prediction matches | Exact full logit arrays | Maximum absolute error | Worst mean absolute error | Joint INT64 MAC checks | Joint INT32 unsafe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|M2|64|64|284,477/284,480|6|11.91185|0.001116596|16|4|
|M4|80|80|116,240/116,240|12|0.3564768|0.0001635588|20|5|

The first-batch stage summaries in the retained D2 receipts compare stage tensor mean and maximum absolute error. They cover the first 16 items, not the entire intermediate tensor corpus. Full split output checks support a separate exact-tensor count. The seed-42 smoke has 16 checkpoint profiles and 24 tested role sites per model (48 profile/role combinations total). It compares four validation examples per model and exercises BER zero plus one deterministic FM2/FM3 draw per role. A zero realized flip is valid; this small check does not estimate sensitivity or substitute for the saved fault studies.

Verified integer execution here consists of two's-complement transforms and exact checked INT64 code MACs in the Joint diagnostic. The main numerical path and the fault transport use decoded FP32 boundaries and independent FP64 summation. Post-dot scales and bias addition remain floating. Native whole-graph execution, integer pooling/requantization parity, FP32 bit flips, scales, multiplier faults, wider packed storage and hardware equivalence are outside the verified representation.

[Per checkpoint](reference-validation.csv) · [First-batch tensors](reference-tensor-stages.csv) · [Logical word smoke](reference-bit-smoke.csv) · [Bounds and bias witnesses](joint-channel-bias-bounds.csv)
