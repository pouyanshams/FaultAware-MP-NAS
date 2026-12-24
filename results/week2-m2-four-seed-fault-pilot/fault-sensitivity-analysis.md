# Fault sensitivity

| Cohort | Role | Greatest mean Macro-F1 loss at BER 1e-3 | Between-seed SD | 95% CI |
|---|---|---|---:|---:|
|M2 (4 seeds)|W|Joint4, 4.03 pp|0.55 pp|[3.16, 4.91] pp|
|M2 (4 seeds)|A|Joint16, 84.66 pp|3.08 pp|[79.77, 89.56] pp|
|M2 (4 seeds)|B|B8, 1.18 pp|1.75 pp|[-1.60, 3.96] pp|
|M4 (4 matched seeds)|W|Joint4, 0.95 pp|0.63 pp|[-0.06, 1.95] pp|
|M4 (4 matched seeds)|A|A4, 4.66 pp|2.11 pp|[1.30, 8.01] pp|
|M4 (4 matched seeds)|B|B4, 0.07 pp|0.31 pp|[-0.43, 0.57] pp|
|M4 (all five seeds)|W|Joint4, 1.09 pp|0.64 pp|[0.30, 1.89] pp|
|M4 (all five seeds)|A|Joint4, 4.61 pp|2.85 pp|[1.07, 8.15] pp|
|M4 (all five seeds)|B|Joint4, 0.02 pp|0.43 pp|[-0.52, 0.55] pp|

These are descriptive maxima across several profiles. The intervals are pointwise Student t intervals across training seeds on the fixed validation fixture. Within-seed mask variation is estimated separately from the ten repetitions. Loss is clean minus faulty. Relative loss divides this difference by the matching clean score and is undefined when the clean score is zero. Conditional estimates use available predictions. Operational accuracy divides correct predictions by all scheduled observations.

The layer/bit table measures realized flips versus eligible bit exposures for the three new seeds. The experiments flip multiple sites concurrently, so performance losses cannot be attributed to individual layers or bits. The seed-42 records lack this per-site breakdown.

The same BER can yield different numbers of flips because eligible tensor sizes and logical word widths vary. Activation masks are drawn per utterance, while parameter masks persist over all 96 utterances in each trial. A role comparison therefore describes both site and persistence under this protocol. A negative mean loss indicates an improvement on the fixed subset and can occur through sampling variation.

[All accuracies, Macro-F1, losses and intervals](aggregate-results.csv) · [Per-seed mask variation](per-seed-results.csv) · [Bit and layer exposures](layer-bit-exposure.csv) · [Macro-F1 curves](figures/fault-rate-curves.png) · [Accuracy curves](figures/fault-rate-accuracy-curves.png)
