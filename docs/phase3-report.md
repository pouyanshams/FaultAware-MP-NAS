# Phase 3 — FP32 reference architectures

4 December 2026. **Architecture implementation and native CPU verification PASS for M1–M5. Phase 2 remains OPEN pending Speech Commands V2.** No reference training epochs or optimizer updates were run by the model verification script. Training sanity checks, quality targets and actual Colab CUDA project verification remain pending.

## Measured architecture results

Counts below come from actual instantiated modules and hooked forward tensor dimensions, not from copied expected values. Two synthetic samples are used for architecture tracing; the forward/backward compatibility probes use four samples/windows. These probe sizes do not change the frozen training batch sizes.

| Model | Trainable parameters | Folded measured / expected | MACs measured / expected | Forward/backward | Dataset compatibility |
|---|---:|---|---|---|---|
| M1 | 77,946 | 77,706 / 77,706 | 12,501,632 / 12,501,632 | PASS, finite FP32 loss/gradients | Actual validated training batch |
| M2 | 23,180 | 22,604 / 22,604 | 2,656,768 / 2,656,768 | PASS, finite FP32 loss/gradients | Synthetic input; pending dataset |
| M3 | 266,896 | 265,864 / 265,864 | 264,192 / 264,192 | PASS, finite FP32 loss/gradients | Actual validated training batch |
| M4 | 38,054 | 37,862 / 37,862 | 2,806,144 / 2,806,144 | PASS, finite FP32 loss/gradients | Actual validated training batch |
| M5 | 27,829 | 27,621 / 27,621 | 1,407,136 / 1,407,136 | PASS, finite FP32 loss/gradients | Actual validated training batch |

## Architecture details and counting convention
- M1: width-16 stem; three two-convolution residual blocks (16/32/64); stride-two SAME_UPPER in blocks 2/3; bias-enabled 1x1 projection shortcuts without BN; second main-path BN precedes addition, then ReLU. Features 16x32x32 → 32x16x16 → 64x8x8; GAP → 10 logits.
- M2: SAME_UPPER stem k10x4/s2 pads (height 4,5; width 1,1); all blocks retain 64x25x5. Four depthwise groups=64 + pointwise blocks; dropout 0.2 after stem and 0.4 before GAP; GAP over all 25x5 locations → 12 logits. No real-data training until its factory is implemented.
- M3: 640 → 128 → 128 → 128 → 128 → 8 → 128 → 128 → 128 → 128 → 640. All nine hidden layers (including bottleneck) use bias-free Dense/BN/ReLU; linear bias-enabled reconstruction output. One shared AE uses the four-device normal-only pool.
- M4: two k5/32 convolutions → maxpool; two k5/64 convolutions → maxpool; channels/time 9x128 → 32x128 → 32x64 → 64x64 → 64x32; GAP → 6 logits.
- M5: k7/16 → pool → k5/32 → pool → k5/64 → pool → k3/64; time lengths 256 → 128 → 64 → 32; GAP → bias-free Dense32/BN/ReLU → linear five-logit output.
- BN eps=1e-3, momentum=0.01, affine/running stats enabled. Kaiming normal fan_in/relu on all Conv/Dense weights, zero affine biases, BN gamma=1/beta=0. No softmax in any classification output.
- MAC per sample = actual Conv weight.numel() times observed output spatial positions; Dense MAC = actual weight.numel(). Groups/depthwise are accounted for by instantiated weight shape. Bias additions, BN, activations, residual sums, pooling and frontends are excluded as specified.
- Theoretical folded parameter count sums each Conv/Dense weight count plus one output-channel bias; BN parameters/buffers are excluded, existing shortcut/output biases counted once. Actual trainable count includes unfused BN gamma/beta. No training model was folded, quantized or replaced.
- User summaries and frozen counts agree. The frozen text supplies omitted details (ResNet BN exceptions, M2 dropouts/padding, M3 bottleneck BN/ReLU and M5 hidden BN); these were implemented rather than generic defaults.

## Integration
- `build_model(config)` validates the frozen configuration, applies FP32 policy and instantiates the actual architecture. Every model supports autograd and returns FP32 logits or linear reconstructions.
- Production CLI builds a real dataset bundle once, seeds each run, creates the actual model/evaluator and passes them to the unchanged TrainingSession. Only explicit `--smoke-test` selects synthetic components and `is_synthetic=True`; the real route passes `False`. A routing regression test prevents fallback to the smoke fixture.
- Added CLI options `--data-root` (or existing TINYFAULT_DATA_ROOT) and `--manifest-root`; frozen YAMLs are unchanged. Model initialization follows existing seed management; optimizer, scheduler, losses, checkpoint/resume, Parquet, test-once ledger and seed protocols are reused.
- Accuracy for M1/M2; confusion-matrix Macro-F1 for M4 all six classes and M5 N/S/V/F, retaining all five-class predictions in FP/FN. M5 class weights come only from the actual bundle training counts through the existing loss builder.
- M3 evaluates each complete clip, reconstructs windows in bounded chunks, computes mean squared error over windows/features, then per-machine ROC-AUC and arithmetic mean across four IDs. No per-window anomaly AUC or pooled-ID replacement.
- Evaluation uses a private DataLoader generator and preserves model train/eval mode. Tests confirm classification evaluation does not consume global training RNG. The deferred training DataLoader behavior was not changed.
- **No training-engine modifications were required.** Native model verification uses CPU only. No MPS or CUDA verification claim is made. Colab T4 access is reported by the user; project execution there remains future work.

## Actual validation and evidence
Interpreter: `/Users/pouyanshams/miniconda3/envs/mlenv/bin/python` (Python 3.12.12, Torch 2.10.0).

```bash
/Users/pouyanshams/miniconda3/envs/mlenv/bin/python scripts/verify_models.py \
  --raw-root /Users/pouyanshams/Desktop/tinyfault-datasets
/Users/pouyanshams/miniconda3/envs/mlenv/bin/python -m unittest discover -s tests -v
```

- Automatic measured count assertions pass for all five folded, trainable and MAC targets. JSON contains all input/intermediate/output dimensions and parameter/forward dtypes.
- Actual CIFAR, ToyCar normal-window, HAR and MIT-BIH batches pass forward, appropriate loss, backward and finite FP32 gradient checks without optimizer updates. Actual-data bundles retain their Phase 2 split/preprocessing fingerprints; no manifests were rewritten. M2 uses only synthetic [4,1,49,10] inputs.
- **71 tests passed, zero failures, zero skips, 8.640 seconds.** Original 62 tests preserved (the temporary safety-stop test was updated to check correct real/synthetic routing). Nine added tests exercise measured targets/shapes, finite backward, same/different seeded initialization, BN/bias/dropout structure, asymmetric padding, F1 Q errors, evaluation RNG, classification evaluation and per-clip AE AUC evaluation.
- Evidence: `results/phase3/model-verification.json` (per-layer trace), `model-verification.log`, `tests-final.log`, `acceptance.json`. The earlier 69-test intermediate run is retained separately in `tests.log`.
- Probe losses are numerical checks on untrained models, not quality results or validation/test metrics. No actual dataset validation/test pass was used for model selection.

## Created and modified files
- Created: `src/tinyfault/models/reference.py`, `src/tinyfault/models/verify.py`, `src/tinyfault/training/reference.py`, `scripts/verify_models.py`, `tests/test_models.py`, this report and ignored `results/phase3/` verification evidence.
- Modified: `src/tinyfault/models/__init__.py`, `src/tinyfault/cli.py`, `tests/test_datasets.py`.
- All prior modifications retained; prior reports/evidence/checkpoints, all dataset code and 16 manifests, scientific documents, dependency pins, YAMLs and Git HEAD remain byte-identical to their pre-Phase-3 values. No staging, commit, Docker, cloud provisioning or raw-data writes.

## Remaining scientific gates
1. Speech Commands V2 pipeline and original data validation remain pending; Phase 2 stays OPEN and actual M2 training is blocked.
2. Training sanity checks (overfit/short deterministic runs and real reference-model interruption/resume) and Colab CUDA project verification are next, not performed here.
3. Validation targets M1>=0.85, M2>=0.90, M3 mean AUC>=0.85 and seed variation gates are unverified until authorized training. Defaults remain five seeds; approved three-seed protocol remains separate.
4. Private loader RNG discrepancy stays documented/deferred. No architecture, split, recipe, quantization, fault-injection or NAS changes were introduced.
