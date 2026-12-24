# Numerical representation for paired-static-v1

This specification records the frozen execution and the logical words exposed to the reference fault study. The checkpoint stores float training weights, scales and observer state, plus narrow bias code buffers where present. It does not contain a complete memory image of a quantized device.

| Width | Logical unsigned word | Signed two's-complement decode | Clean W/B range | Clean A range | Code carrier |
|---:|---|---|---|---|---|
| 4 | 0…15 | −8…7 | −7…7 | −8…7, affine | int8 |
| 8 | 0…255 | −128…127 | −127…127 | −128…127, affine | int8 |
| 12 | 0…4,095 | −2,048…2,047 | −2,047…2,047 | −2,048…2,047, affine | int16 |
| 16 | 0…65,535 | −32,768…32,767 | −32,767…32,767 | −32,767…32,767, symmetric | int16 |
| 32 | Out of scope | Out of scope | FP32 pass-through | FP32 pass-through | FP32 |

“32” in this table is the paired-static profile label. The historical native Q1/Q2 workflow uses product-scale B32, a different representation. A code carrier may hold unused high bits. Only the logical low bits participate in the experiment. No physical sub-byte packing, byte order, address mapping or hardware upset rate is inferred.

## Encoding, decoding and graph boundaries

For finite value x, positive finite FP32 scale s, and integer zero point z, encode `q = clamp(round_half_away(x / s) + z, qmin, qmax)`, using binary64 for the quotient and rounding. Decode in FP32 as `float32(q − z) * s`. Halfway values round away from zero before zero-point addition. Clipping is at the clean quantizer. Nonfinite reconstructions are rejected. Zero is representable exactly. W uses per-output-channel symmetric scales (z = 0), including the output channel of each depthwise group. Training selects a deterministic MSE clipping scale from a 100-point grid, preferring the larger threshold in a tie. B uses one independently fitted symmetric scale per affine bias vector, also with z = 0. A uses one scale and zero point per site. The extrema observer uses 0.99 EMA during training, includes zero in the affine range, and freezes at evaluation. A16 is symmetric with z = 0.

| Profiles (b = 4, 8, 12, 16) | W operand | A operand and output logits | B operand | Accumulator in frozen QAT | Reference integer computation |
|---|---|---|---|---|---|
| Wb | Decoded signed per-channel code | FP32 input, intermediates and logits | Folded FP32 bias | Floating affine | FP64 dot over decoded inputs and weights. No integer activation operand |
| Ab | FP32 folded weights | Quantized input and designated activation sites, including the final logits; decoded FP32 for use | Folded FP32 bias | Floating affine | FP64 dot over FP32 weights and decoded input. No integer weight operand |
| Bb | FP32 folded weights | FP32 throughout, including logits | Decoded independent signed bias code | Floating affine | FP64 dot with decoded bias. No integer dot domain |
| Jointb | Decoded signed per-channel code | Quantized at A sites including final logits; decoded FP32 for use | Decoded independent signed bias code | Floating affine | Additional checked INT64 code MAC, followed by scalar scale product and floating bias/epilogue |

Frozen activation outputs follow the terminal op in each affine/ReLU/evaluation-dropout chain. Pools can have their own observer grid. M2 uses SAME_UPPER stem/grouped depthwise convolution, pointwise convolution, global mean, flatten and dense logits. M4 uses 1D convolutions, max pooling, global mean, flatten and dense logits. Flatten transports the domain. Padding supplies decoded zero (centered code 0 in integer MAC); it is not an injected stored activation. Neither graph has a residual merge. A future integer residual add would require a common lattice and an independently defined rounding/overflow order. There is no native requantization multiplier or shift in this protocol.

## Logical bit faults

Encode the signed integer as `u = q mod 2^b` and decode `u` as `u − 2^b` if its sign bit is set. Bit 0 has weight +1, bit b−2 has weight +2^(b−2), and bit b−1 has weight −2^(b−1). XOR flips any selected subset of these positions. Repeating the same flip restores the original word. Flat entries use logical row-major order keyed by layer, role and slot. W/B masks persist per FM3 trial; activation masks are keyed to the sample under FM2. A bit fault applies to a stored code after clean encoding and before decode. In symmetric encoders, corruption may reach the most-negative code even though encoding never emits it. That code is a valid physical pattern in the declared word and is decoded without re-clipping, wrapping an accumulator, or silently repairing it. Masks outside the word and invalid integer inputs are rejected. Arithmetic nonfiniteness or checked bound violations remain explicit failures.

[Per-profile export support](native-export-support-matrix.csv)
