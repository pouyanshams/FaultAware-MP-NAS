# Week 1 model complexity

Counts come from tracing actual PyTorch operators with FP32 inputs and reading the resulting tensor shapes. Input and output shapes below exclude the batch dimension. [Layer-level measurements](../results/week1/model-complexity.json) · [Counting conventions](phase0-spec-v1.md)

| Model | Input | Output | Trainable parameters | Folded parameters | MACs per input |
| --- | --- | --- | ---: | ---: | ---: |
| [M1](../configs/m1_resnet8.yaml) | 3 × 32 × 32 | 10 logits | 77,946 | 77,706 | 12,501,632 |
| [M2](../configs/m2_dscnn.yaml) | 1 × 49 × 10 | 12 logits | 23,180 | 22,604 | 2,656,768 |
| [M3](../configs/m3_autoencoder.yaml) | 640 | 640 reconstructed values | 266,896 | 265,864 | 264,192 |
| [M4](../configs/m4_har_cnn.yaml) | 9 × 128 | 6 logits | 38,054 | 37,862 | 2,806,144 |
| [M5](../configs/m5_mitbih_cnn.yaml) | 1 × 256 | 5 logits | 27,829 | 27,621 | 1,407,136 |

## Architectures

- **M1.** ResNet-8. A 3×3 stem feeds three residual stages with widths 16, 32, and 64. Stages two and three downsample with stride 2 and use projection shortcuts. Global average pooling feeds the classifier. [Configuration](../configs/m1_resnet8.yaml)
- **M2.** DS-CNN. A 10×4 stride-2 stem feeds four 3×3 depthwise and 1×1 pointwise blocks of width 64. Global average pooling feeds the classifier. [Configuration](../configs/m2_dscnn.yaml)
- **M3.** Fully connected autoencoder. Four 128-unit encoder layers lead to an 8-unit bottleneck. Four 128-unit decoder layers lead to a 640-element linear reconstruction. [Configuration](../configs/m3_autoencoder.yaml)
- **M4.** 1D CNN. Two kernel-5 convolutions at width 32 and two at width 64 form two stages, each followed by max pooling. Global average pooling feeds the activity classifier. [Configuration](../configs/m4_har_cnn.yaml)
- **M5.** 1D CNN. Four convolution layers use kernels 7, 5, 5, and 3 at widths 16, 32, 64, and 64. Max pooling follows the first three layers. Global average pooling feeds a 32-unit hidden layer and the classifier. [Configuration](../configs/m5_mitbih_cnn.yaml)

Trainable parameters include the BatchNorm affine terms. Folded counts include convolution and dense weights plus one bias per output. MACs count the convolution weight elements at each output position and each dense weight once per input. The totals exclude frontend computation, separate BatchNorm operations, nonlinearities, bias addition, residual addition, and pooling. ToyCar reports one 640-element window.

```bash
python scripts/verify_models.py --output /tmp/week1-model-complexity.json
```
