# Scientific analysis

The M2 four-seed estimates are provisional. M4 includes five seeds. The paired comparisons use the four common numeric QAT seed labels.
Accuracy and Macro-F1 are percentages. Cells are mean ± sample SD across independently verified seed pairs. Parenthetical ranges for the paired differences are two-sided 95% Student t intervals in percentage points.

|Profile|M2 validation Accuracy|M2 test Accuracy|M4 validation Macro-F1|M4 test Macro-F1|Common-seed M2 Δ Accuracy vs FP32|Common-seed M4 Δ Macro-F1 vs FP32|
|---|---:|---:|---:|---:|---:|---:|
|W4|86.35 ± 2.61|85.66 ± 2.24|94.55 ± 1.52|92.64 ± 0.61|-7.02 [-11.12, -2.93]|-1.80 [-3.22, -0.37]|
|W8|93.45 ± 0.17|93.12 ± 0.41|93.45 ± 1.69|92.17 ± 0.61|+0.08 [-0.02, +0.17]|-3.02 [-5.06, -0.99]|
|W12|93.48 ± 0.15|93.17 ± 0.44|93.47 ± 1.55|92.16 ± 0.77|+0.10 [-0.02, +0.22]|-3.03 [-4.88, -1.18]|
|W16|93.44 ± 0.28|93.16 ± 0.41|93.52 ± 1.58|92.17 ± 0.78|+0.07 [-0.21, +0.34]|-3.05 [-4.98, -1.11]|
|A4|56.06 ± 6.57|54.17 ± 6.52|91.21 ± 0.89|88.40 ± 0.80|-37.32 [-47.67, -26.96]|-5.56 [-7.96, -3.15]|
|A8|93.33 ± 0.18|93.14 ± 0.45|93.65 ± 1.81|92.28 ± 0.80|-0.04 [-0.23, +0.14]|-2.90 [-5.08, -0.72]|
|A12|93.45 ± 0.23|93.19 ± 0.36|93.45 ± 1.44|92.27 ± 0.76|+0.07 [-0.15, +0.30]|-3.10 [-4.73, -1.46]|
|A16|93.50 ± 0.23|93.24 ± 0.47|93.38 ± 1.42|92.25 ± 0.77|+0.12 [-0.06, +0.31]|-3.15 [-4.77, -1.53]|
|B4|93.49 ± 0.21|93.26 ± 0.51|93.57 ± 1.66|92.08 ± 0.89|+0.11 [-0.05, +0.28]|-2.88 [-4.79, -0.97]|
|B8|93.53 ± 0.25|93.24 ± 0.45|93.55 ± 1.53|92.18 ± 0.74|+0.16 [-0.08, +0.40]|-3.05 [-4.91, -1.19]|
|B12|93.49 ± 0.22|93.24 ± 0.47|93.45 ± 1.42|92.23 ± 0.78|+0.11 [-0.06, +0.28]|-3.13 [-4.74, -1.52]|
|B16|93.48 ± 0.20|93.26 ± 0.40|93.50 ± 1.57|92.22 ± 0.73|+0.11 [-0.03, +0.25]|-3.03 [-4.95, -1.11]|
|Joint4|45.71 ± 6.88|44.68 ± 6.86|90.70 ± 1.92|88.03 ± 1.60|-47.67 [-58.65, -36.69]|-6.51 [-8.19, -4.82]|
|Joint8|93.30 ± 0.16|93.11 ± 0.33|93.70 ± 1.82|92.33 ± 0.78|-0.07 [-0.29, +0.15]|-2.85 [-5.00, -0.70]|
|Joint12|93.40 ± 0.27|93.24 ± 0.49|93.52 ± 1.52|92.25 ± 0.77|+0.03 [-0.23, +0.28]|-3.03 [-4.87, -1.19]|
|Joint16|93.45 ± 0.20|93.21 ± 0.52|93.46 ± 1.58|92.24 ± 0.77|+0.07 [-0.07, +0.22]|-3.07 [-5.01, -1.13]|


The traced topologies perform 2,656,768 affine MACs per M2 clip and 2,806,144 per M4 window, unchanged across profiles. Folded FP32 coefficient payloads are 90,416 and 151,448 bytes, respectively. Low-bit payload estimates add stored parameter scales but omit allocator, layout and operator overhead. CPU trial timers measure the actual reference software cost; they do not measure accelerator latency, energy, compression or deployable SRAM.
