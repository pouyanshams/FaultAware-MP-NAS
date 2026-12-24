# Native export scope and blockers

The current native export path requires a **certified native simulator graph**, signed A8 at every activation boundary and W8 at every affine. The affine bias is B32 on the product scale, with fixed-point requantization. Trying to export an unchanged archived mixed-static model hits an earlier graph-lowering rejection on both architectures. The profile-level gates below remain even if a wrapper is recognized.

| Group | M2 native lowering rejects | M4 native lowering rejects | Semantic gate after adapter recognition |
|---|---|---|---|
| W4/W8/W12/W16 | `_WeightOnly` at input | `_WeightOnly` at input | FP32 input/activations/logits and folded FP32 bias, no integer input lattice. W4/W12/W16 also differ from W8. |
| A4/A8/A12/A16 | Raw `SameConv2d` at first affine | Raw `Conv1d` at first affine | FP32 weights/bias require mixed affine transport. A4/A12 use a different affine domain; A16 is symmetric with zero point zero and an int16 carrier. |
| B4/B8/B12/B16 | `StaticAffine` at input | `StaticAffine` at input | Both MAC operands are FP32. The independently scaled narrow bias cannot be re-labeled accumulator B32. |
| Joint4/Joint8/Joint12/Joint16 | `StaticAffine` at first affine | `StaticAffine` at first affine | Every Joint bias uses a separate lattice. Joint8 matches widths W8/A8 only. Joint4/12/16 fail W/A width constraints. Joint16 fails the conservative INT32 proof on all nine included checkpoints. |

The first rejected node is a diagnostic of this pipeline. It does not show that the underlying convolution operation is globally unsupported by TFLite Micro. M2 SAME_UPPER padding and depthwise group layout must be lowered faithfully; M4 needs a compatible 1D layout and pool boundaries. Both need precision-specific zero points, per-output-channel scales and requantization placement checked after graph lowering. A wider carrier alone does not legalize the arithmetic. The historical trained Q1 controls establish host parity only for those separately hashed graphs.

All 32 current model/profile combinations are validated for the recorded fake-quant pipeline and logical word reference. All eight Joint model/profile combinations also have verified integer dot execution with a floating epilogue. There is no faithful native export or verified hardware execution. A bounded reference simulator is sufficient for the present software fault questions at the declared sites, widths and mask models. It is not a basis for a physical device or native fault parity claim.

[Export support and first lowering errors](native-export-support-matrix.csv) · [Bias and overflow](bias-and-overflow-policy.md)
