# Week 2 D3 · M2 real-data preliminary parity

December 11, 2026, Tehran time. All matched integer frames were bit-identical. The verification used 1,000 frozen validation examples and the zero-optimizer-update M2 Q1 diagnostic artifact.

## Selection and data identity

The run used the existing verified private Speech Commands v0.02 mount at `/kaggle/input/datasets/pouyanshaams/tinyfault-datasets/raw_archives/speech_commands_v0.02`. It matched the 4,445-example frozen validation manifest and selected the prescribed 1,000 IDs in order, including 921 speech WAVs and 79 generated-silence examples. It verified SHA-256 for every selected speech WAV, all six background-noise WAVs, and both official split-list files against the archived manifest. Silence examples used the original validation source file, offset, and gain. Held-out audio was outside the evaluation. The corpus was accessed through its existing reference.

| Fingerprint | SHA-256 |
| --- | --- |
| Published compressed manifest | `b5eabbcc2099ee94a4808041b3d809bc1422f12853ce37056e14838853ee7694` |
| Frozen split assignments | `e2d972b3fa42087e42017a7309b2090d94a064775fa0a96fc792c2ea06bbb39d` |
| Frozen preprocessing | `dc99dc8b7ee01dfaeeb3a225c7235b73ff23529ae84db6d7f5d2941d8c682af4` |
| Ordered selection | `55158adee46e2cc95250f350270d5e3b10082525aecf87c290316546db34bd21` |
| Validation-only binding | `f9c2d3b244d1fb28ac0eb86cc0b0e81a87c3765e126cd7f690ceaed51beedc24` |

## Artifacts and environment

The minimal input archive contains the required D2/D3 and shared M2 inference sources, one diagnostic state, one TFLite export, the pinned runner and build evidence, the frozen validation metadata, and the dependency pins. Every member hash was checked inside the notebook before extraction. The source snapshot excludes training entry points, unrelated checkpoints, raw audio, and credentials.

| Artifact | SHA-256 |
| --- | --- |
| Verified M2 seed-0 FP32 initializer receipt | `763b16bcc8b7b08497eb9f47ec46c1b05245f0920b9c3b21f325c93f654a2587` |
| D2 quantization state | `6f085d539c0d4cfcc71b5bd15a5dfb2fc41958a286a23f5b329fa3b4af26c309` |
| mapping.json | `4a91ae716e420bcb309dd5382875d1e8e1088160a90d0c91ba7488ad794d7f31` |
| model.tflite | `0355a44e95ba26b61189b64f2d8cecb29a0e79dfc9665ff6d3a0b8d16b90d8a5` |
| qat-diagnostic.pt | `a78479826fe5b0909e6139cc88ed59fa6fa7e31e733ff0d91c152993208702f4` |
| tflm-reference | `5b8e51dae86852376ccc6f93cd404f3a297c601e7f3e9c0bd0dd484abec3eeff` |
| Version 9 input archive | `dea2d9c90747a195a3eb1f16b0f69a10a237959910b62c3e183a00775c73da5f` |

The existing private Kaggle notebook ran version 9 on Linux x86-64 with Python 3.12.12 and PyTorch 2.10.0+cpu. The archived frontend pins were NumPy 2.3.4, SciPy 1.16.3, librosa 0.11.0, and SoundFile 0.13.1. The unchanged TFLite Micro binary was built from `330b1747c9d51c0e394f51a2a34ff42deb9b95f5` with `TFLITE_SINGLE_ROUNDING=0`. GPU and TPU stayed disabled. Kaggle reported the same GPU quota usage before and after the retry.

## Bit-exact trace

The D2 simulator and TFLite Micro consumed identical encoded inputs. The pinned runner captured each int8 operator output before arena reuse, and the existing D3 comparison matched the input, every intermediate operator output, and final output in logical element order. The check covered 15,000 integer tensor frames and 11 prepared fixed-point parameter frames. Validation loading and comparison took 36.164 seconds.

| Operator index | Tensor index | D2 layer | Operator | Shape | Differing frames |
| ---: | ---: | --- | --- | --- | ---: |
| -1 | 0 | input | INPUT | 1×49×10×1 | 0 |
| 0 | 1 | 0.0 | CONV_2D | 1×25×5×64 | 0 |
| 1 | 4 | 2.0 | DEPTHWISE_CONV_2D | 1×25×5×64 | 0 |
| 2 | 7 | 3.0 | CONV_2D | 1×25×5×64 | 0 |
| 3 | 10 | 4.0 | DEPTHWISE_CONV_2D | 1×25×5×64 | 0 |
| 4 | 13 | 5.0 | CONV_2D | 1×25×5×64 | 0 |
| 5 | 16 | 6.0 | DEPTHWISE_CONV_2D | 1×25×5×64 | 0 |
| 6 | 19 | 7.0 | CONV_2D | 1×25×5×64 | 0 |
| 7 | 22 | 8.0 | DEPTHWISE_CONV_2D | 1×25×5×64 | 0 |
| 8 | 25 | 9.0 | CONV_2D | 1×25×5×64 | 0 |
| 9 | 29 | 11 | AVERAGE_POOL_2D | 1×1×1×64 | 0 |
| 10 | 28 | 11 | QUANTIZE | 1×1×1×64 | 0 |
| 11 | 30 | _12 | RESHAPE | 1×64 | 0 |
| 12 | 31 | 13 | FULLY_CONNECTED | 1×12 | 0 |
| -2 | 31 | output | OUTPUT | 1×12 | 0 |

No first mismatch was recorded.

## Retry history and reproduction

- Version 7 verified the input archive but the MCP save omitted its private dataset reference, so it stopped before reading audio.
- Version 8 used the official Kaggle SDK to attach that reference to the same private CPU notebook. Its dependency check identified missing `cloudpickle` before inference.
- Version 9 restored only the previously recorded `cloudpickle==3.1.3` pin. The transferred model files, code, and validation binding are byte-identical to version 8.

The version 9 input archive and member receipts are in `version-9-inputs/`. The notebook's first cell defines `ENCODED_BUNDLE` as the Base64 contents of that ZIP. Its second cell is the saved `notebook-body.py`. The body verifies the archive and members, uses the attached verified dataset, installs pinned dependencies, and executes the original comparison. The notebook output directory contains the runtime logs, exact comparison JSON with per-tensor code hashes, and its original SHA-256 receipt. Versions 7 and 8 and their verified failure evidence are preserved separately.

```sh
cd results/week2-d3-m2-real-parity-20261211
shasum -a 256 -c SHA256SUMS.txt
(cd version-9-outputs && shasum -a 256 -c SHA256SUMS.txt)
```

This is preliminary M2 evidence. No optimizer updates were performed. The final D3 check on the validation-median trained Q1 checkpoint, D5 production, and D6 remain outside this run.
