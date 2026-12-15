# TinyFault Week 2 D1 affine epilogue compatibility

14 December 2026

**Both affine epilogues are technically valid FP32 inference alternatives on the tested CPU path. Neither is a drop-in replacement for frozen QAT, the integer deployment graph, or D1 weight-and-bias folding.** The pinned TFLite Micro library ran the isolated float operators using built-in kernels. The unchanged TinyFault runner rejected those float graphs. The certified int8 surrogate ran in that unchanged runner, but its codes differed from the intended FP32 epilogue followed by quantization. [Machine-readable summary](../results/week2-d1-affine-epilogue-compatibility/summary.json) · [Prior D1 resolution](week2-d1-folding-resolution.md)

## 1. Numerical behavior

Let `z = FP32(Wx + b)` be the original rounded affine output. The pinned CPU BatchNorm path is reproduced by multiplying `z` by channel scale `a` and adding channel offset `c`, with separate FP32 rounding of the product and addition. The experiment computes `a` from the FP32 reciprocal of the square root of running variance plus epsilon, then applies gamma. It computes `c = beta − mean × a` with a wider product and subtraction followed by one FP32 conversion. [Candidate implementation](../results/week2-d1-folding-resolution/candidates.py)

| Candidate | Stored representation | Forward boundary |
|---|---|---|
| FP32 affine epilogue | Original affine weights and bias, plus per-channel `a` and `c`. | Run the original affine, then multiply by `a` and add `c`. |
| Power-of-two epilogue | Move the channel factor `p = 2^floor(log2(abs(a)))` into the affine coefficients. Store the residual `a/p` and offset `c`. Use `p = 1` for zero scale. | Run the scaled affine, then multiply by `a/p` and add `c`. The prototype verifies coefficient scaling is lossless before execution. |

Both preserve the original rounded affine boundary in the recorded CPU executions. A kernel implementation can avoid an intermediate write if it preserves both specified rounding points. A contracted multiply-add can change the result. Power-of-two scaling depends on the operand range and execution order, and the M2 and M3 fixture factors vary by channel. The 65 retained D1 comparisons across all five models had zero error in two CPU processes. The deployed QAT recipe requires absorption into weights and biases. Both candidates retain an activation operation and therefore fall outside that requirement, including on M4. [D1 numerical and deterministic replay evidence](../results/week2-d1-folding-resolution/summary.json) · [Original Week 2 contract](../../week2-plan.md)

## 2. QAT graph and trained checkpoints

The semantic placement is immediately after the convolution or dense dot and **before** its following ReLU, residual merge, dropout, or stored activation quantizer. For M1, normalization in the residual paths must precede the corresponding addition. Keeping a single observer after the epilogue preserves the location of the existing storage boundary in model space. Putting an observer before the epilogue inserts an additional quantization step. The current folded QAT graph chooses its quantized output endpoint by following the affine through adjacent identity, ReLU and applicable dropout nodes. It does not propagate an observer domain through the epilogue multiplication and addition. [QAT implementation](../src/tinyfault/qat/model.py)

The unchanged QAT constructor rejected both candidate graphs on all five architectures. It reported downstream affines with no quantized input. I then inserted an explicit float leaf after the first affine in a copy of each archived QAT graph, before the existing identity/ReLU/quantizer sequence. The unchanged D2 lowerer rejected the leaf at `lower_graph` on all five architectures. This structural probe did not execute a trained model with the leaf attached. [Checkpoint and FX audit](../results/week2-d1-affine-epilogue-compatibility/archive-audit.json)

All 40 completed production QAT best checkpoints loaded on CPU and reproduced their original simulator quantization hashes and certification records. The best, last and archive artifacts were hashed. The M1 epoch-2 saved files load and can be lowered, but the campaign is partial and has no trained Q1 median or completed D5 row. The original FP32 checkpoints supply BN running statistics, gamma and beta. The trained QAT checkpoints store the already-folded, subsequently optimized weights, fixed bias and observer state. They lack the original intermediate representation and its pre-BN activation distribution. Applying the old BN constants to the trained folded dot would apply the transformation twice. Inverting the folded tensors with original initialization statistics would change the parameter basis, and zero-scale channels are not invertible. [Archive audit](../results/week2-d1-affine-epilogue-compatibility/archive-audit.json) · [M1 readiness evidence](week2-m1-d6-readiness-report.md)

A forward epilogue also changes the gradient with respect to the affine output by the channel scale. The power-of-two representation changes the optimized coordinate system and its SGD/Adam, decay and clipping behavior. The existing STE acts on the quantizer inputs it was built for. Even when a binary rescaling could preserve weight codes if scales were co-rescaled, that would not establish equality of learned clipping, biases, observer histories or training updates. A new FP32-only inference route can use the original FP32 checkpoints with no calibration. A quantized route with an extra boundary needs a new preactivation scale and zero point. A changed QAT graph needs approved calibration and validation of training behavior, plus fresh training if used to produce new QAT checkpoint evidence.

## 3. Integer arithmetic and the counterexample

The frozen affine uses symmetric signed weight codes with per-output-channel scales `s_w`, a per-tensor activation scale and zero point `(s_x, z_x)`, and int32 accumulation. It forms the bias code using the unit `s_x × s_w`, then adds it with checked int32 arithmetic. The ratio `s_x × s_w / s_y` is represented by a nonnegative Q31 multiplier and a signed shift. The simulator checks left-shift and bias-addition bounds, applies the double-rounding high multiply and power-of-two division, adds the output zero point and saturates to the output domain. A fused ReLU clamps to at least the output zero point. The current graph stores int8 or int16 activation codes at its observer boundaries. It has no exposed pre-requantization int32 activation edge for an independently scheduled float epilogue. [Integer operators](../src/tinyfault/integer/operators.py) · [Requantization and guards](../src/tinyfault/integer/arithmetic.py)

A same-accumulator implementation could absorb sign into its signed weight codes, use a positive scale and combine the offset into the int32 bias unit, then requantize once. Zero slope needs a zero weight code with a valid positive scale. If implemented by collapsing the coefficient transform back into the original affine, it loses the original rounded FP32 output boundary. A fused FP32 epilogue can preserve that boundary, but implementing the FP32 behavior inside an integer-only runtime would require a distinct numerical contract and independent kernel evidence.

I tested a supported int8 representation using a depthwise 1×1 convolution for the channelwise tail. Each channel uses a signed weight code of magnitude one, a positive scale equal to the magnitude of the tail slope, and an int32 quantized offset. This also handles negative signs and zero slopes in the unit fixtures. The model probes reuse each existing first-layer output domain as a **hypothetical** signed preactivation lattice, without calibrating a new one. For each of the ten cases I enumerated all 256 input codes per channel and compared against the FP32 tail on that same grid followed by the frozen-style output encoder and clamp. Both methods were tested independently with their own tail slopes. [Operator probes](../results/week2-d1-affine-epilogue-compatibility/epilogue_probes.py)

| Model | Codes tested per candidate | FP32 epilogue mismatches (max codes) | Power-of-two epilogue mismatches (max codes) |
|---|---:|---:|---:|
| M1 | 4,096 | 998 (7) | 1,249 (1) |
| M2 | 16,384 | 1,576 (1) | 3,841 (1) |
| M3 | 32,768 | 81 (1) | 8,401 (1) |
| M4 | 8,192 | 1,483 (1) | 1,933 (1) |
| M5 | 4,096 | 1,044 (2) | 1,077 (1) |

Every surrogate passed static accumulator and requantization checks. The largest measured conservative biased accumulator bound was `30293` in magnitude. The observed shifts span `-8 to 4` across the fixtures. All ten surrogates matched the unchanged TFLite Micro int8 runner's prepared-parameter and activation trace outputs. That comparison verifies representation of the **surrogate**, for which rounded int32 bias and double rounding can already change codes even on the selected grid. It supplies no D2 acceptance result. [Pinned host frames and verification](../results/week2-d1-affine-epilogue-compatibility/host-results.json)

A separate collision witness shows information loss at the new input boundary. For M2's power-of-two tail in channel 0, FP32 inputs `0.05650955` and `0.14897974` both encode to **−127** on the hypothetical preactivation lattice, while the FP32 tail and final encoder produce **−127** and **−125**. An operation that receives only the shared input code cannot reproduce both outputs. A wider activation type would be a different lattice and storage contract. The frozen D3 exporter accepts Q1 W8/A8 only. M2 Q2 seed 4 retains its frozen failed D2 receipt at **4,390/4,445 (98.7627%)**, deferred and open. [Original M2 seed-4 receipt](../results/week2-m2-q2-s4-resume-20261214.EA3REZ/production-receipt.json)

## 4. TFLite and TFLite Micro

The current exporter writes schema-v3 FlatBuffers with TensorFlow 2.20.0 schema bindings and FlatBuffers 25.12.19. It serializes a certified integer graph through an explicit allowlist. It has no float epilogue lowering. The retained TFLite Micro library is commit `330b1747c9d51c0e394f51a2a34ff42deb9b95f5` with double rounding enabled. I inspected the pinned source archive and existing runner's eight built-in registrations. The latter excludes `MUL` and requires int8 input and traced tensors. [D3 export and arbitration](week2-d3-technical-report.md) · [Exporter](../src/tinyfault/tflm/export.py) · [Frozen runner](../scripts/tflm_reference/runner.cc)

| Path | Verified result | Scope |
|---|---|---|
| TFLite 2.20.0 CPU reference interpreter | FP32 broadcast `MUL` then `ADD` preserved every fixture output bit. Int8 depthwise `CONV_2D` matched the simulator surrogate. | Ten fixtures per type, first affine pair of each model and each candidate. |
| Isolated pinned TFLite Micro host harness | Both FP32 built-ins ran bit for bit. Existing int8 depthwise kernel matched all surrogate output codes. | Host CPU, registered built-ins. One spatial position per operator fixture. |
| Unchanged TinyFault D3 runner | Accepted all int8 surrogate graphs, including all 512 prepared Q31 multiplier/shift pairs and the instrumented operator framing. Rejected each FP32 graph with a missing `MUL` registration. | Current integer-only runner and frozen trace format. |
| Full candidate TFLite export and target deploy | **BLOCKED** for the exact candidates under the frozen graph, quantization and runtime contract. | No full candidate FlatBuffer, qualified MCU execution, or resource budget evidence. |

The compatibility harness registered built-in `MUL`, `ADD` and `DEPTHWISE_CONV_2D`. The experiment linked the verified retained reference library and used the compiler from the stopped D3 build container after the slim runner image proved to have no compiler. No custom operator was required for the fixtures. The proposed float route would require a float-capable export and runtime contract, float activation storage and profiling on the intended target. A custom fused kernel for a new arithmetic contract would require separate authorization, maintained fixed-point and rounding tests, exporter support, fault-site identity and target release coverage. [Host harness](../results/week2-d1-affine-epilogue-compatibility/compatibility_runner.cc) · [Offline host build](../results/week2-d1-affine-epilogue-compatibility/host-build.log) · [Fixture outputs](../results/week2-d1-affine-epilogue-compatibility/host-results.json)

## 5. Per-model deployment comparison

| Model | Original D1 | Both FP32 candidates | Frozen QAT and checkpoints | Integer deployment | TFLite and Micro evidence | Deployment limit |
|---|---|---|---|---|---|---|
| M1 ResNet8 | Fail | 10/10 exact archived comparisons | No drop-in. Two epoch-2 files are partial. | Surrogate runs with code differences. | Float operator fixture passes. Preliminary Q1 D3 control only. | Residual normalization precedes merge. Trained M1 D3 is still missing. |
| M2 DSCNN | Fail | 15/15 exact | No drop-in. Ten completed QAT checkpoints verified. | Surrogate runs with code differences. | Float fixture passes. Trained Q1 D3 is archived. | Depthwise/pointwise tail scales vary. Q2 seed 4 original D2 remains open. |
| M3 ToyCar AE | Fail | 15/15 exact | No drop-in. Ten completed QAT checkpoints verified. | Surrogate runs with code differences. | Float fixture passes. Trained Q1 D3 is archived. | Nine short dense epilogues per window. Latency multiplies across 340 windows per clip. |
| M4 HAR CNN | **Pass, native** | 10/10 exact | No drop-in. Ten completed QAT checkpoints verified. | Surrogate runs with code differences. | Float fixture passes. Trained Q1 D3 is archived. | Keep the native passing D1 path. The original M4 seed-1 D2 issue remains. |
| M5 MIT-BIH CNN | Fail | 15/15 exact | No drop-in. Ten completed QAT checkpoints verified. | Surrogate runs with code differences. | Float fixture passes. Trained Q1 D3 is archived. | Temporal and hidden-dense tails add distinct storage points. |

All float fixture passes use the isolated host harness. Full candidate TFLite Micro compatibility is blocked in every row. [Archive and FlatBuffer inventory](../results/week2-d1-affine-epilogue-compatibility/archive-audit.json)

## 6. Resources and host timing

The table gives measured in-memory parameter and buffer payload bytes for seed 0. Both candidates have the same size. Existing int8 sizes come from the retained trained median FlatBuffers or the preliminary M1 export. A full compiled alternative model's size is **UNKNOWN**. One explicit float tail creates a multiply result of the same size as its input. With separate non-in-place multiply and add, the preactivation and temporary product may coexist while the result is written. The local ledger budgets up to twice the largest FP32 site tensor beyond the original output at that point, excluding convolution scratch, allocator overhead and concurrent graph tensors. This is a tensor-size calculation and does not measure process peak memory or an embedded arena delta.

| Model | Full-fold FP32 → each candidate (bytes) | Retained Q1 FlatBuffer bytes | BN pairs | Extra multiplies and adds, each, per example | Largest extra FP32 tensor bytes per example | Isolated host arena bytes, FP32 / int8 |
|---|---:|---:|---:|---:|---:|---:|
| M1 | 310,824 → 311,784 | 92,728 preliminary | 7 | 73,728 | 65,536 | 896 / 896 |
| M2 | 90,416 → 92,720 | 43,344 | 9 | 72,000 | 32,000 | 1,280 / 1,376 |
| M3 | 1,063,456 → 1,067,584 | 314,896 | 9 | 1,032 | 512 | 1,792 / 2,016 |
| M4 | 151,448 → 152,216 | 46,776 | 4 | 16,384 | 16,384 | 1,024 / 1,056 |
| M5 | 110,484 → 111,316 | 37,624 | 5 | 14,368 | 16,384 | 896 / 896 |

The standalone host arena values are measured allocator usage for one spatial position in one first-layer probe. Their difference cannot be applied to a full network. For a hypothetical extra int8 activation boundary, the largest one-example site sizes are 16,384, 8,000, 128, 4,096, 4,096 bytes for M1 through M5 respectively, before arena reuse. Flash overhead would also include operator metadata and constants. Target MCU RAM, flash delta and latency are **UNKNOWN**.

In-memory PyTorch benchmarking used one Mac CPU thread, three warmups per graph and 21 timed passes with rotated order. Inputs were the first retained D1 validation batch for seed 0. Timing excludes feature loading and metric computation. The same receipt includes batch-one measurements. These are host PyTorch observations and do not estimate MCU or GPU runtime. [FP32 benchmark and tensor ledger](../results/week2-d1-affine-epilogue-compatibility/fp32-benchmark.json)

| Model | Examples per timed batch | Full fold median ms | FP32 epilogue median ms | Power-of-two median ms | Candidate median overhead vs full fold |
|---|---:|---:|---:|---:|---:|
| M1 | 128 | 125.339 | 139.379 | 140.757 | +11.2% / +12.3% |
| M2 | 100 | 99.644 | 111.871 | 111.139 | +12.3% / +11.5% |
| M3 | 340 | 0.733 | 1.110 | 1.076 | +51.6% / +46.8% |
| M4 | 64 | 82.569 | 83.604 | 83.659 | +1.3% / +1.3% |
| M5 | 256 | 212.451 | 218.576 | 219.323 | +2.9% / +3.2% |

Extra multiply/add passes and memory traffic are especially relevant for M1 and M2's spatial activations. M3 has fewer elements per window, yet the extra operators are significant relative to the small baseline forward on this host. Power-of-two folding did not remove the output passes, and the two candidates give no consistent host latency advantage over each other. A fused epilogue may reduce traffic if it preserves the two FP32 operations' rounding. Target measurements would still be needed to establish fit.

## 7. Acceptance and next decisions

| Classification | FP32 affine epilogue | Power-of-two epilogue |
|---|---|---|
| ORIGINAL D1 PASS | **No.** Affine parameters and output normalization remain separate. | **No.** The binary factor folds, while the residual output affine remains. |
| ALTERNATIVE IMPLEMENTATION — TECHNICALLY VALID | **Yes** on the pinned CPU FP32 reference probes and standalone float kernels. | **Yes** on the same probes, conditional on safe scaling and the original FP32 rounding sequence. |
| QAT COMPATIBLE | **No** with the frozen builder or stored QAT checkpoints. | **No** with the frozen builder or stored QAT checkpoints. |
| INTEGER COMPATIBLE | **No** for unchanged semantics. Supported int8 surrogate differs. | **No** for unchanged semantics. Power-of-two factors do not recover information discarded by the added lattice. |
| TFLITE MICRO COMPATIBLE | **Yes** for isolated float built-ins with an explicit resolver. **No** for the frozen integer artifact. | Same verified scope. |
| PRODUCTION READY | **No.** End-to-end compatibility and target budgets are unverified. | **No.** End-to-end compatibility and target budgets are unverified. |
| BLOCKED | Full deployment requires a scientific decision on allowed arithmetic and an explicitly authorized integration path. | The same blockers apply, with additional proof needed for binary scaling on the target backend. |

Keep the certified integer artifacts and native M4 pass as the production evidence. For an explicitly authorized FP32 inference-only route, the plain epilogue is the simpler candidate because it avoids a new scaled weight basis. The precise D1 deviation would be allowing a materialized or fused output multiply/add at the original rounded affine boundary in place of absorbing all BN into weights and bias. The owner would need to approve that change in the Definition of Done and specify the backend and rounding contract. It would leave the original strict D1 result recorded.

An integer research route would need approval for a new preactivation representation and its effect on fault sites, calibration, rounding, saturation and bias ranges. Then independently validate exact operator codes and prepared parameters on the pinned TFLite Micro host, preserve the original D2 receipts and gate, select trained D3 medians by the original protocol, and measure target RAM, flash and latency. Any training, replacement checkpoints, new test evaluation, production run or Week 3 work requires separate authorization.

## Verification

The 48 CPU tests cover all five model graphs, export schema and integer arithmetic, with six additional compatibility regression cases. The archive scan, operator probes, runtime build, host verification and benchmark have isolated entry points in the result directory. The source archive, retained library, runner, checkpoint inventory, inputs and new artifacts have SHA-256 integrity records. Eighty best and last artifacts from the 40 completed QAT rows were checked along with the partial M1 files. The Git index and HEAD matched their starting state. [CPU tests](../results/week2-d1-affine-epilogue-compatibility/cpu-tests.log) · [Integrity manifest](../results/week2-d1-affine-epilogue-compatibility/SHA256SUMS.txt)
