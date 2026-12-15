# Week 2 D3 · TFLite Micro export and parity

## Method

D3 serializes the certified D2 Q1 graph into a schema-v3 TFLite FlatBuffer. The exporter uses the D2 int8 weights, int32 bias codes, per-channel weight scales, and per-tensor activation scales and zero points. The Python bindings from TensorFlow 2.20.0 and FlatBuffers 25.12.19 are used only to serialize the graph. The interpreter is TFLite Micro at `330b1747c9d51c0e394f51a2a34ff42deb9b95f5`, built for Linux x86-64 with reference int8 kernels and `TFLITE_SINGLE_ROUNDING=0`.

| D2 operator | TFLM mapping |
| --- | --- |
| Spatial or temporal convolution | `CONV_2D` with OHWI weights. Temporal convolution uses NHWC height 1. The exporter verifies that TFLM `SAME` or `VALID` produces the original padding, strides, and dilation. |
| Depthwise convolution | `DEPTHWISE_CONV_2D` with `1HWC` weights and per-channel quantization on axis 3. |
| Dense | `FULLY_CONNECTED` with per-output-channel weights on axis 0. |
| Residual addition | `ADD` with separately prepared branch multipliers and shifts. |
| Max or global average pooling | `MAX_POOL_2D` or `AVERAGE_POOL_2D` in the input code lattice, followed by `QUANTIZE` when the output lattice differs. |
| Flatten after global pooling | `RESHAPE` after the spatial axes have size one, which preserves channel order. |

The int8 comparison uses identities for the D2 layer, TFLM operator, and TFLM tensor index. After each invocation, a host-only hook copies the output codes before the interpreter releases temporary allocations or advances to the next operator. The runner also emits the input codes, final output codes, and the multipliers and shifts prepared by TFLM. The comparison reorders D2 tensors into the TFLM layout and checks exact equality. Each tensor record includes the number of differing code or fixed-point comparisons and a SHA-256 over the observed codes in selection order. The first discrepancy includes sample identity, shape, coordinates, codes, maximum absolute code difference, and differing element count.

## Frozen validation selections

IDs come from the original Week 1 validation files. Sorting uses the SHA-256 of the exact UTF-8 Phase 0 prefix, a null byte, and the exact UTF-8 ID, with UTF-8 ID bytes as the tie-breaker. The ordered 1,000 IDs are checked against the frozen compact JSON fingerprint before inference.

| Model | Pool | Selected units | Ordered ID SHA-256 |
| --- | ---: | --- | --- |
| M1 CIFAR-10 | 5,000 | 1,000 images | `f576e47448f7d48c722aa1a064fa1deae6b77df6342a5a680274c3f4785359ed` |
| M2 Speech Commands V2 | 4,445 | 1,000 examples, including 79 generated-silence IDs | `55158adee46e2cc95250f350270d5e3b10082525aecf87c290316546db34bd21` |
| M3 ToyCar | 1,231 | 1,000 clips, comprising 340,000 windows in original clip order | `96cce62c9cde56c79c226ef25f56d06c46c8130bc509b66a4757400dce2dc827` |
| M4 UCI HAR | 1,453 | 1,000 inertial windows | `26cbb36d4f45a47850925eba27bef750eeef5fcfbd760421b09e500b3e1a1fbd` |
| M5 MIT-BIH | 9,709 | 1,000 ECG beats | `4d9435492e3a2eafb761f010345a0403601d528118537ff32059380fcd90568d` |

## Preliminary checkpoint provenance

The D2 diagnostic states were reproduced from their verified seed-0 Week 1 best checkpoints on one CPU thread. Each used one original eight-sample synthetic observer pass with seed `20261211` and zero optimizer updates. All five initializer SHA-256 values and D2 quantization-state SHA-256 values matched the original D2 receipts. Each exported model's source and quantization receipts are stored with its tensor map and selected IDs.

## Reference build receipt

The build and invocations ran inside a Linux amd64 Debian 12.12 container on the Apple Silicon Mac. The runner is an x86-64 ELF executed through Docker's CPU emulation. GCC/G++ reported `12.2.0` (Debian `12.2.0-14+deb12u1`), and GNU Make reported `4.3`. The library used `TARGET=linux`, `TARGET_ARCH=x86_64`, `OPTIMIZED_KERNEL_DIR=`, `CO_PROCESSOR=`, and `ADDITIONAL_DEFINES="-DTFLITE_SINGLE_ROUNDING=0 -DTINYFAULT_HOST_TRACE"`. The pinned Makefile also supplied `TF_LITE_DISABLE_X86_NEON`. The build uses the pinned releases of gemmlowp, ruy, FlatBuffers C++ 25.9.23, kissfft v130, and Pigweed recorded in the dependency archive receipt.

| Artifact | SHA-256 |
| --- | --- |
| TFLM source archive | `838dfbd686fb7f94c47a5997738cca66ab26c7782dfff41d4442cf31e1a76fb9` |
| Reference static library | `e461645f65b1585b9112f1937c0f40fcc4310c3400053457a91bd111aba47779` |
| Trace runner | `5b8e51dae86852376ccc6f93cd404f3a297c601e7f3e9c0bd0dd484abec3eeff` |

Comparing 706 upstream C/C++ source files against the build tree identified one changed file, `micro_interpreter_graph.cc`, which contains the snapshot hook. The build log records the compiler command lines. The first attempt stopped while generating an upstream example fixture that is unused by the reference library. The final build disables example/test rule generation. A retry also exposed that Debian's Python 3.11 tar module lacked the extraction-filter option. The successful build verified the same Pigweed archive SHA-256 and extracted it with system tar.

## CPU tests and operator checks

All 143 repository CPU tests passed, including eight new D3 tests. The native runner loaded and invoked all five exported graphs. Across three deterministic synthetic probes per graph, the D2 input, all operator outputs, prepared multipliers and shifts, and final int8 codes matched the reference runner exactly. Disabling the trace hook at runtime produced the same final code hashes for all five graphs. M2's synthetic probes exercised its export and its operators. Its real-input comparison still requires a verified Speech Commands v0.02 corpus mount.

## Preliminary real-input results

All four local corpora matched the original checkpoint split and preprocessing fingerprints. Across 343,000 real validation inferences, the reference runner and D2 agreed on all 4,124,000 input, intermediate, and final tensor frames. All prepared fixed-point parameter sets matched. There was no first mismatch in these four comparisons. For ToyCar, the full sequence of 340 windows was compared for each of the 1,000 clips.

| Model | TFLM operators | Prepared parameter sets | Real validation inputs | Operator output frames with differences | Final output frames with differences |
| --- | ---: | ---: | --- | ---: | ---: |
| M1 | 16 | 14 | 1,000 | 0 | 0 |
| M2 | 13 | 11 | No local corpus | — | — |
| M3 | 10 | 10 | 340,000 | 0 | 0 |
| M4 | 10 | 6 | 1,000 | 0 | 0 |
| M5 | 12 | 7 | 1,000 | 0 | 0 |

| Model | Export bytes | Model SHA-256 |
| --- | ---: | --- |
| M1 | 92,728 | `8a101239d540f3bc109953812f5bb6a2aeb6ed2deb2419f47c19cd9b69942ee6` |
| M2 | 43,344 | `0355a44e95ba26b61189b64f2d8cecb29a0e79dfc9665ff6d3a0b8d16b90d8a5` |
| M3 | 314,896 | `6959f8d8b7c4ab43a8bbd42119ffc099cf6eb318ed155069c975adec05c606fb` |
| M4 | 46,456 | `85c6ca3e95bb86d00c9ea75072fb63927eb1e83dc8fa84479365198a960f3c80` |
| M5 | 37,184 | `a9d54f883625f048343e92dd045123c93c7c261fab76ca93fc4c936c6d595d98` |

Each `M*/real.json` lists the comparison by operator and tensor index, including the exact shape, mismatch count, and running code hash. The `M*/mapping.json` files contain the matching D2 layer IDs, prepared integer parameters, ordered IDs, and exact model and quantization-state receipts. M2's `fixture.json` contains its three synthetic probe comparisons. A verified Speech Commands v0.02 mount is still required for real M2 parity. There was no held-out test inference in this audit.

During the first CIFAR-10 and ToyCar attempts, the host disk filled while Docker was streaming and logging traces. Docker reported an overlay filesystem I/O error and stopped. The failed-run logs are retained. After clearing only reproducible D3 temporary inputs and restarting the local runtime, CIFAR-10 and ToyCar were rerun from the start with the same model and runner hashes and Docker logging disabled. The table uses the two complete reruns.

Final D3 acceptance remains pending. The reproduced states were preliminary, with synthetic observer inputs and zero optimizer updates. Each model still needs the parity check on the median-validation seed from its completed Q1 cohort, using the same frozen IDs. The D1 real-checkpoint FP32 folding findings remain documented separately.

## Reproduction

Install the export-only dependencies from `requirements/d3-export.txt` in a CPU environment for TinyFault. For the host build, place the pinned TFLM archive at `tflm-source.tar.gz` in a fresh build directory. Optionally place the five upstream dependency archives in `dependency-archives/` using the filenames and hashes in `scripts/tflm_reference/prepare_dependencies.py`. The build script verifies the TFLM source archive and records the compiler, package versions, compile flags, dependency file digests, and generated binary digests.

```sh
docker run --rm --platform linux/amd64 \
  -v "$build_dir:/work" -v "$PWD/scripts/tflm_reference:/d3:ro" \
  debian@sha256:d5d3f9c23164ea16f31852f95bd5959aad1c5e854332fe00f7b3a20fcc9f635c \
  bash /d3/build.sh > "$build_dir/build.log" 2>&1
```

After Q1 production evidence is available, run the following with the frozen Q1 configuration, its intact median seed best checkpoint, and the original validation data. On Linux x86-64, `--runner` can point to the native host binary. On another host, use an executable wrapper that forwards the model path and its binary streams to the pinned Linux x86-64 runner. For Docker, use `--log-driver=none` so Docker does not duplicate the binary trace into a growing container log. Preserve the comparison JSON and the runner's exit status.

```sh
python -B scripts/validate_tflm.py \
  --config "$q1_config" --checkpoint "$best_checkpoint" \
  --checkpoint-sha256 "$best_sha256" --data-root "$raw_data_root" \
  --runner "$reference_runner" --cohort "$q1_parquet" \
  --output-dir "$new_evidence_dir"
```

The CLI checks checkpoint, split, preprocessing, and source identities. With a cohort ledger it requires five complete production Q1 rows from one environment and source, sorts by validation metric and seed, and verifies that the supplied checkpoint is the median row's validation-selected epoch. It selects from validation IDs without consulting class labels or test metrics. A code or fixed-point mismatch produces a nonzero exit status.

## Changes and artifact preservation

- `src/tinyfault/tflm/{__init__,export,parity,selection,validation}.py` contains the D3 export, mapping, deterministic selection, and streaming comparison.
- `scripts/tflm_reference/{build.sh,instrument.py,prepare_dependencies.py,runner.cc}` contains the pinned build and instrumented reference runner.
- `scripts/validate_tflm.py` is the checkpoint and validation parity entry point.
- `tests/test_tflm.py` covers serialization, tensor metadata, operator mapping and code layout, frozen IDs, median checkpoint selection, arena snapshots, and first-mismatch localization.
- `requirements/d3-export.txt` pins the export-only Python dependencies.
- `results/week2-d3-preliminary-20261211/` holds the separate local diagnostics, build logs and receipts, checkpoint replay evidence, exported models, and comparison JSON files.

All 19 files with pre-existing D1, D2, or documentation edits retained their original SHA-256 values. All 63 Week 1 publication receipts, all 25 best and 25 last checkpoint hashes, and the M1 and M2 immutable campaign archive hashes were verified. Git HEAD remained `24e72c4` and the index remained clean.

```sh
cd results/week2-d3-preliminary-20261211
shasum -a 256 -c SHA256SUMS.txt
```
