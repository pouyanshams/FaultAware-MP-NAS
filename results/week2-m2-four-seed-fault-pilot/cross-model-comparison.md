# Matched M2/M4 comparison

Matched training-seed IDs are 42, 256, 512, 1024. Each model retains its own frozen validation subset, checkpoint-specific clean reference and task metrics. BER, word semantics, repetition counts and aggregation match. Tensor sizes, counts of eligible bits, examples, baselines, architectures, and training tasks differ. The model-to-model contrast is descriptive; equal training-seed IDs do not create paired observations across tasks. The `full` M4 rows retain all five seeds, and `matched` M4 rows use the shared IDs only.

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

[Matched contrasts for every profile, role and BER](cross-model-matched.csv) · [Full and matched statistics](aggregate-results.csv) · [Archived M4 analysis](../week2-m2-m4-technical-closure/fault-injection-analysis.md)
