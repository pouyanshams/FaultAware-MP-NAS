# Five-seed matched M2/M4 comparisons
Seed IDs are 42, 256, 512, 1024 and 2027 for both models. Cross-model differences are descriptive because checkpoints, tasks and validation examples differ. Positive degradation means clean minus faulty. Intervals are pointwise, based on five seed means on fixed validation sets.
| Model | BER | Role | Most sensitive profile by mean Macro-F1 loss | Mean ± sample SD (pp) | 95% CI (pp) |
|---|---:|---|---|---:|---:|
| M2 | 0.00001 | W | Joint4 | 0.25 ± 0.78 | [-0.72, 1.21] |
| M2 | 0.00001 | A | Joint16 | 2.31 ± 1.35 | [0.64, 3.99] |
| M2 | 0.00001 | B | Joint12 | 0.02 ± 0.05 | [-0.04, 0.08] |
| M2 | 0.0001 | W | Joint4 | 0.93 ± 2.22 | [-1.83, 3.68] |
| M2 | 0.0001 | A | Joint16 | 24.99 ± 3.93 | [20.11, 29.87] |
| M2 | 0.0001 | B | B4 | 0.36 ± 0.73 | [-0.55, 1.27] |
| M2 | 0.001 | W | Joint4 | 3.99 ± 0.49 | [3.39, 4.59] |
| M2 | 0.001 | A | A16 | 84.98 ± 2.73 | [81.59, 88.38] |
| M2 | 0.001 | B | B8 | 1.30 ± 1.54 | [-0.60, 3.21] |
| M4 | 0.00001 | W | W8 | 0.11 ± 0.33 | [-0.30, 0.52] |
| M4 | 0.00001 | A | A4 | 0.13 ± 0.08 | [0.03, 0.23] |
| M4 | 0.00001 | B | B12 | 0.00 ± 0.00 | [0.00, 0.00] |
| M4 | 0.0001 | W | Joint4 | 0.35 ± 0.45 | [-0.21, 0.91] |
| M4 | 0.0001 | A | A4 | 0.92 ± 0.47 | [0.34, 1.50] |
| M4 | 0.0001 | B | B16 | 0.03 ± 0.06 | [-0.05, 0.11] |
| M4 | 0.001 | W | Joint4 | 1.09 ± 0.64 | [0.30, 1.89] |
| M4 | 0.001 | A | Joint4 | 4.61 ± 2.85 | [1.07, 8.15] |
| M4 | 0.001 | B | Joint4 | 0.02 ± 0.43 | [-0.52, 0.55] |

[Every profile contrast](fault-cross-model.csv) · [Full statistics and intervals](fault-summary.csv)
