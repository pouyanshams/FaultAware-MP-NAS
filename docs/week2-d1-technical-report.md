# Week 2 D1 technical report

December 11, 2026

**D1 is implemented, tested, and accepted for progression with documented numerical limitations.** All **118 CPU tests passed**, including 14 D1 tests. The strict real-checkpoint FP32 BatchNorm folding equivalence requirement remains **unresolved for M1, M3, and M5**. The frozen criterion is a maximum absolute difference of **at most `1e-5`** between the unfused and folded FP32 outputs. D2 requires separate authorization.

## Implementation and CPU verification

D1 implements BatchNorm folding, per-output-channel symmetric W2/W4/W8 fake quantization, per-tensor asymmetric A4/A8 and symmetric A16 fake quantization, the straight-through estimator, the 100-candidate per-channel MSE clipping search, and activation observers with EMA decay `0.99`. It recomputes int32 bias codes from the fixed folded FP32 biases and current scales. The CPU suite covers quantizer golden values, frozen observers during validation, and exact restoration of observer, clipping, and quantization state in a fresh process. [D1 implementation](../src/tinyfault/qat/) · [D1 tests](../tests/test_qat.py)

## BatchNorm folding investigation

The folding transformation matched an independent FP64 formula across **all 170 affine/BatchNorm pairs** in the **25 original validation-selected production checkpoints**. The audit checked the running means and variances, gamma and beta, epsilon, original bias handling, and grouping and depthwise layout. All production pairs used epsilon `0.001`. Folded and unfused inference shared the same input tensors and evaluation settings. The all-FP64 run checked mathematical equivalence. The FP32 run checked the separate frozen numerical requirement.

### Exact final-output measurements

Each value is the maximum absolute final-output error across seeds 0–4 for the stated probe. The FP64→FP32 column forms the folded parameters in FP64, then stores them and runs inference in FP32 against the original unfused FP32 model. The all-FP64 column compares folded and unfused models with FP64 inference.

| Model | Probe | FP32 fold and inference | FP64→FP32 | All FP64 |
| --- | --- | ---: | ---: | ---: |
| M1 | 8 synthetic Gaussian inputs in model space | `5.7220458984375e-06` | `6.9141387939453125e-06` | `1.2434497875801753e-14` |
| M1 | 128 real CIFAR-10 validation images | `6.29425048828125e-05` | `8.106231689453125e-05` | `2.842170943040401e-14` |
| M2 | 8 synthetic Gaussian inputs in model space | `5.7220458984375e-06` | `7.152557373046875e-06` | `8.881784197001252e-15` |
| M2 | 32 synthetic audio clips via the frozen MFCC frontend | `8.58306884765625e-06` | `1.239776611328125e-05` | `1.199040866595169e-14` |
| M3 | 8 synthetic Gaussian inputs in model space | `4.57763671875e-05` | `4.76837158203125e-05` | `8.171241461241152e-14` |
| M3 | 1 real ToyCar validation clip, all 340 windows | `0.0040569305419921875` | `0.003421783447265625` | `1.255884285455977e-11` |
| M3 | 8 real ToyCar validation clips, all 2,720 windows | `0.011218070983886719` | `0.012053966522216797` | `1.3912426766182762e-11` |
| M4 | 8 synthetic Gaussian inputs in model space | `1.9073486328125e-06` | `2.384185791015625e-06` | `3.552713678800501e-15` |
| M4 | 64 real UCI HAR validation windows | `3.2186508178710938e-06` | `3.814697265625e-06` | `7.105427357601002e-15` |
| M5 | 8 synthetic Gaussian inputs in model space | `5.7220458984375e-05` | `6.866455078125e-05` | `1.4210854715202004e-13` |
| M5 | 32 real MIT-BIH validation beats | `1.33514404296875e-05` | `1.52587890625e-05` | `1.9539925233402755e-14` |
| M5 | 256 real MIT-BIH validation beats | `1.9073486328125e-05` | `1.9073486328125e-05` | `3.4638958368304884e-14` |

M2 used synthetic model-space tensors and synthetic waveforms processed through the frozen MFCC frontend. The real Speech Commands corpus was outside this investigation. M2 real-input folding equivalence therefore remains unverified. M4 met the strict bound on the sampled real validation windows.

### Numerical interpretation

The same-input comparisons found the first nonzero FP32 error at the first affine/BatchNorm pair in every checkpoint and probe. Folding changes where FP32 rounding occurs by moving the normalization scale into the affine coefficients. Subsequent layers can amplify the difference. On M3 seed 2, decoder pair `21 → 22` differed by `4.291534423828125e-06` with the same input tensor on both paths and `0.004679456353187561` when each path received its own preceding output. The FP64 controls support mathematical correctness. Forming coefficients in FP64 and then returning to FP32 storage and inference did not consistently reduce the error or meet the frozen tolerance.

## Disposition and evidence

The existing implementation, quantization parameters, and numerical tolerance are retained. Acceptance for progression records the implemented and tested D1 scope while leaving the strict FP32 folding requirement open for M1, M3, and M5. The audit evidence includes 4,345 per-layer comparison rows with absolute, relative, and RMS errors, plus 170 parameter-audit rows.

| Preserved audit file | SHA-256 |
| --- | --- |
| `batchnorm-folding-report.md` | `55b36b266651355ba88ad82aac377ce68a3777d157b3e32fa11f6ee09ecea937` |
| `per-layer-errors.csv` | `ae771cf2e0b3a70e0b370f7d481a7d739aa949664a8cf6b13201d5804b67336d` |
| `bn-parameters.csv` | `d1b67fa8858977a9a606b27d9845e922f36eb4b42402429530c11f0f88d5b810` |
| `summary.json` | `f9f31974bac97262f9ae8987bc09f04b5bb7e6b169084c89836373750c9a8704` |
