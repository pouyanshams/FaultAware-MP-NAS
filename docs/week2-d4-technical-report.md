# Week 2 D4 · Fault-injection library v1

D4 is complete against the frozen unit-test criteria. It implements FM1, FM2, FM2b, FM3, FM4, and FM5 against the existing D2 integer graph. All 160 repository CPU tests passed, including 17 new D4 tests, in 44.727 seconds. The evidence in this report comes from deterministic CPU fixtures.

## Implementation and injection points

The library builds an inventory from D2's materialized steps. Activation faults run after the operator returns its requantized and clamped integer codes. D2 stores the returned faulty codes and gives them to subsequent convolutions, pooling, residual addition, and other consumers. Tests intercepted the actual downstream arguments for M1's signed residual branch and residual sum, M2's depthwise and pointwise operators, M3's encoder and decoder, and M4 and M5's temporal convolution and pooling. A final M3 output fault was also checked directly. The inventory excludes raw input, transient accumulators, FP32 values, alias-only flatten views, and packing padding.

Stored parameter sites include affine weights and biases, per-channel affine requantization coefficients, the three residual requantizers, and the stored pool requantizer. A same-scale pool can bypass its stored requantizer as in D2. The residual preshift constant is part of its arithmetic and has no materialized Q tensor. Tensor identities are `[layer, role, slot]`. Residual Q slots enumerate the left branch, right branch, then output. FM1 walks the fixed D2 producer order, then the stored sites at each producer, starting with A, W, and B, followed by multiplier and shift of each requantizer. Entry indices use row-major logical shape before width-specific bit selection. These identities are stable across quantization profiles.

The injector interprets each word at its declared width, applies XOR or clears and sets stuck bits, and recovers its signed two's-complement value. Arithmetic receives the resulting signed code directly. Thus low-bit W minima and the A16 code `-32768` can appear even though the clean quantizers exclude some of those codes.

| Mode | Scope and lifetime |
| --- | --- |
| FM1 | One uniformly selected stored entry and one uniformly selected bit per input. A is the default. Explicit W, B, or Q filters permit parameter diagnostics. A fixed-bit filter first removes entries whose storage width cannot address the bit. |
| FM2 | One independent binary64 uniform per eligible A bit and one transient mask per input. |
| FM2b | Per-input and per-tensor Poisson burst count, then a uniform length, word, and within-word start for each burst. Overlaps are OR-combined before XOR. |
| FM3 | Independent W/B/Q flips with one persistent mask per tensor in the trial. |
| FM4 | Independent persistent W/B/Q faulty-cell and stuck-value streams. |
| FM5 | Independent persistent A faulty-cell and stuck-value streams. The same per-tensor activation-buffer masks are reused across inputs. |

Layer and tensor-kind filters can be combined with a fixed bit where permitted. The Q filter expands to Q_MULT and Q_SHIFT. Empty eligible scopes raise a configuration error. FM2b accepts layer and kind filters and rejects a fixed bit. FM2b requires a BER that rounds to less than one in binary64 because no finite Poisson rate attains a distinct-bit BER of one.

The trial runner creates temporary graph and operator views with out-of-place tensor overrides. The original graph owns its clean parameters throughout execution, including when D2 rejects a corrupted code or a log sink raises an exception. Tests check disabled and zero-BER identity, signed bit patterns through INT32, persistent masks, restoration, and all supported storage widths.

## Canonical RNG and replay

The library canonically serializes BER as a plain decimal string, with JSON null for FM1. SHA-256 derives the 32-byte trial digest from the frozen trial fields. A second SHA-256 derives each stream using the raw trial digest and the sample, tensor, and purpose keys. The entire stream digest initializes NumPy 2.3.4 PCG64 as an unsigned big-endian integer. FM1 uses a null tensor key, and persistent modes use a null sample key. M3 input keys serialize as `[clip_id, zero_based_window_index]`. Independent masks draw in row-major entry order, with increasing eligible bit positions within each entry. Chunked generation preserves the draw schedule.

The required `[0,7,"FM1",null]` and `["train/5",null,"single-flip"]` vector reproduced stream digest `8579ea2a2dd9298945a4d96ec429b51890522f06bee8a285d103fe51013895d5` and first raw PCG64 word `0x34eca8287acc0ef5`. Tests also compare exact logged injections after input reordering, rebatching, and reversed threaded invocation, and compare independent masks directly against the frozen draw schedule across a chunk boundary.

A streaming log sink receives model and checkpoint identity, the D2 quantization hash, canonical trial and scope, sample and mask sample IDs, tensor identity, shape and width, entry, bit, and clean and faulty signed codes. Burst attempts record their length and location. Each burst summary records attempts, lengths, distinct bits, and realized BER. Classification decision rows join to injection rows by trial and sample ID, and persistent parameter rows are joined by trial. For M3, `score_clip` joins window events to a full clip outcome and uses the original ToyCar clip-level mean squared reconstruction error. If corrupted parameters make D2 arithmetic invalid, an error event records the checked diagnostic and the decision is unavailable.

The first D4 test run exposed a log sink exception that D2 classified as an arithmetic error because it occurred inside an operator call. The corrected wrapper propagates a distinct `FaultLogError` with the original exception as its cause. The final suite tested this path for both persistent parameter modes and persistent activation masks.

## Statistical checks

Independent BER tests fixed training seed 0 and trial index 7 before generation. FM2 used sample ID `train/5`. Each draw used 1,600,000 eligible bits at BER 0.001, with a two-sided exact binomial test.

| Mode | Flips or faulty cells | Realized rate | Binomial p-value | Stuck-at-0 / stuck-at-1 | 50/50 p-value |
| --- | ---: | ---: | ---: | ---: | ---: |
| FM2 | 1,596 | 0.00099750 | 0.930241 | — | — |
| FM3 | 1,574 | 0.00098375 | 0.523593 | — | — |
| FM4 | 1,700 | 0.00106250 | 0.013268 | 841 / 859 | 0.680124 |
| FM5 | 1,614 | 0.00100875 | 0.726193 | 779 / 835 | 0.170973 |

For FM4 and FM5, the table counts cells assigned a stuck value, including assignments that leave the original bit unchanged. FM1 drew 5,000 times across five entries in two different storage widths. The entry counts were `[1013,986,1019,931,1051]` with chi-square p-value 0.088407. Conditional bit-uniformity p-values were 0.037629 for width four and 0.511312 for width eight.

At width four, exact per-position burst coverage was `(11/18, 8/9, 8/9, 11/18)`. Calibration used 64 bisection steps on the frozen interval for the rate per word. With 32 width-four entries, target BER 0.025 gave a Poisson rate of 1.080695826486 per mask. The mean distinct-bit BER for 4,096 independently keyed masks was 0.02520943, with 99% t interval [0.02421627, 0.02620259] across mask-level rates. The length counts for lengths 2, 3, and 4 were 1,481, 1,502, and 1,484 (uniformity p-value 0.917011). Uniform start p-values were 0.555373 and 0.535742 for lengths two and three. Length four has a single legal start. A separate deterministic overlap vector verified word confinement, OR composition, and distinct-bit accounting.

## Exact accumulator correction

For a single flipped stored W bit, the affected channel's delta is the new signed W minus the clean W. D2 supplies the clean dot product and existing padding, alignment, and grouped geometry. The correction is the selected centered input coefficient times the delta at every affected output position. The correction is added with D2's checked int32 addition, followed by the ordinary checked bias add, requantization, and clamp. When FM1 also computes a clean classifier decision for logging, the relevant clean accumulator is captured in that pass and reused.

The optimization requires prefix-safe dot-product bounds for both weight states over the full activation storage range. When either cannot be certified, D2's full checked computation is used. Multiple W faults and stuck-at masks use full recomputation. Exact golden comparisons cover dense, spatial including asymmetric padding, depthwise, grouped temporal convolution, signed coefficients, negative deltas, and INT32 boundary behavior. Tests also compare D2's overflow diagnostic on the uncertifiable full-recomputation path.

## Reproduction and limitations

Run the complete repository CPU suite with the existing environment plus the D3 export dependencies.

```sh
python -B -m unittest discover -s tests -v
```

For a diagnostic caller, bind a verified D2 simulator and checkpoint SHA-256, then supply encoded inputs and their exact frozen IDs. The log sink can write each event as a separate JSON line without retaining the full trace.

```python
from tinyfault.faults import FaultTrial, Scope, Trial

trial = Trial(training_seed=0, trial_index=7, mode="FM2", ber="1e-3")
plan = FaultTrial(simulator, "M4", checkpoint_sha256, trial, Scope(bit=3))
faulted_codes = plan.run(encoded_inputs, validation_ids, log=log_event)
```

D2 continues to reject negative requantization multipliers, shifts outside its supported range, and actual INT32 overflow. D4 retains and logs the corrupted bits and propagates the checked error. A general guarantee of A16 execution remains outside the certified clean D2 scope. No D5, D6, QAT production, held-out evaluation, or sensitivity campaign was run.

## Files and preservation

- `src/tinyfault/faults/{__init__,rng,masks,execution,shortcut}.py` implements the public API, RNG, sparse masks, D2 integration, and weight correction.
- `tests/test_faults.py` contains the deterministic CPU checks and emits the statistical receipts.
- `docs/week2-d4-technical-report.md` records the implementation and results.
- `results/week2-d4-cpu-20261211/` contains the local test log and verification receipts.

All 32 pre-existing modified or untracked files retained their original SHA-256. All 63 Week 1 publication receipts, all 25 best and 25 last FP32 checkpoint hashes, the M1 and M2 immutable archive hashes, and all 57 D3 evidence receipts matched. The Git index remained clean at HEAD `24e72c4`.
