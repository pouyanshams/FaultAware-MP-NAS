# Provisional four-seed M2 fault injection pilot

The study combines **2,160 new trials** and **720 archived seed-42 trials** for **2,880 M2 trials** across seeds 42, 256, 512 and 1024. The new evaluation used 48 checkpoints and **207,360 sample-trial observations** from 96 fixed validation utterances. All 48 checkpoints exactly reproduced their archived clean logits. The new trials recorded zero checked errors and zero unavailable predictions. The recorded trial time was 22.50 minutes on one CPU thread.

## Largest mean M2 Macro-F1 loss by role and BER

| Logical BER | Weight | Activation | Bias |
|---|---:|---:|---:|
| 10⁻⁵ | Joint4, 0.25 pp | Joint16, 1.91 pp | Joint12, 0.03 pp |
| 10⁻⁴ | Joint4, 0.81 pp | Joint16, 24.39 pp | B4, 0.45 pp |
| 10⁻³ | Joint4, 4.03 pp | Joint16, 84.66 pp | B8, 1.18 pp |

At BER 10⁻³, Joint16 activation faults reduced mean Accuracy from 91.67% to 11.77% and mean Macro-F1 from 91.68% to 7.02%. The Macro-F1 loss was 84.66 ± 3.08 percentage points across the four training seeds. The matched four-seed M4 Joint16 Macro-F1 loss was 4.65 ± 1.61 pp. The study compares different validation fixtures under the same mask policy. It does not isolate a width effect or infer an architecture cause.

[Methods](methodology.md) · [Per-trial data](per-trial-results.csv) · [Per-seed statistics](per-seed-results.csv) · [Aggregate data](aggregate-results.csv) · [Matched comparison](cross-model-comparison.md) · [Reproducibility](reproducibility.md)
