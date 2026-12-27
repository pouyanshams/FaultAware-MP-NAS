# Week 2 scientific reproduction

## Verify the release from saved evidence

From the repository root, use Python 3.12 or later. These checks read published rows and perform no inference.

```sh
python scripts/verify_week2_release.py
(cd results/week2-five-seed && shasum -a 256 -c SHA256SUMS.txt)
```

The verifier checks the QAT experiment grid, epoch and seed pairing, recomputes QAT and FP32 aggregates and paired differences, checks D2 thresholds and Joint16 bounds, then recomputes fault-trial, between-seed and matched-model summaries. Release means use equal weight per seed. Confidence intervals use Student's t with four degrees of freedom. The CSV values retain saved precision and the report uses rounded percentages. Sample-trial availability, checked errors and conditional metrics use separate fields.

## Software reference and replay

The published [corrected mask implementation](../../src/tinyfault/faults/masks.py) validates logical widths, signed carriers, word indices and sparse XOR updates. The [logical-bit reference](../../scripts/week2_bit_reference.py), [independent D2 reference](../../scripts/d2_extended_reference.py) and [FM2/FM3 replay adapter](../../scripts/week2_fault_replay.py) expose the relevant encoding, fault placement, decode and restoration. The replay adapter retains the placement and sparse before/after accounting used for the final M2 seed. The frozen seed, trial index, role, mode, BER, tensor identity and sample identity define the mask stream. Positive and negative codes are handled with two's-complement sign extension. FP32 pass-through operands have no eligible logical bits.

Use Python 3.12.12, NumPy 2.3.4 and PyTorch 2.10.0 for the reference environment. The repository dependency files specify the remaining packages. The following regression suite uses synthetic fixtures and reads no held-out data.

```sh
PYTHONPATH=src:scripts:tests OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m unittest test_faults test_logical_masks test_week2_bit_reference test_week2_fault_replay
```

For checkpoint-level replay, supply an already constructed, frozen quantized graph loaded from the trusted epoch-50 checkpoint and its ordered CPU FP32 validation features and sample IDs to `replay_trial(model, features, sample_ids, seed, role, ber, repeat)`. It returns clean and faulty logits and precise sparse row-major XOR changes with original and modified integer codes. Use the canonical model configurations, [paired initializer hashes](paired-training-recipes.json), frozen split and manifest identities, and corresponding authorized checkpoints and validation features. Access to the local source archives and ordered fixtures is required for checkpoint-level replay. This release distributes the experiment-level numeric tables and reference code. It omits private datasets, raw predictions and checkpoints. Previously archived scalar-only trials lack their original per-sample faulty scores. Reproducing the aggregate tables requires no checkpoint or data access.

## Evidence lineage

The local sealed source is `results/week2-final-closure/`. It contains `SHA256SUMS.txt`, checkpoint evidence, the D2 comparison inventory, and the independently verified Seed 2027 trial payloads. The local A4 source is `results/m2-a4-seed2027-investigation/`. Publication uses scientific projections of those CSVs, preserving numerical values and omitting operational columns. [Source digests](source-digests.json) identify the sealed inputs and exact mask sources.

| Public evidence | Original file or record |
| --- | --- |
| QAT | Final closure `per-seed-results.csv`, `final-qat-results.csv` and `qat-paired-comparisons.csv` |
| FP32 and complexity | Final seed analysis `fp32-baselines.csv`, `fp32-aggregate.csv` and `complexity.csv` |
| Numerical comparison | Final closure `d2-results.csv`, the frozen reference and historical native export analyses |
| Fault evidence | Final closure `final-fault-trials.csv`, `fault-per-seed-results.csv`, `final-fault-results.csv`, `cross-model-matched.csv` and `independent-fault-audit.json` |
| A4 diagnostic | `epoch-trajectories.csv`, `observer-states.csv`, `counterfactuals.csv` and `activation-trajectory-96.csv` |
| Dataset and training | [Dataset documentation](../../docs/dataset-documentation.md), [architecture configs](../../configs/), [frozen QAT recipes](paired-training-recipes.json) and [M2 frontend comparison](frontend-comparison.json) |
| Figure source | Final closure figures and the archived A4 validation diagnostics |

Historical evidence is retained under its original scope. The final 7,200 rows exclude exploratory probes, the earlier integer D6 campaign, and Week 3.
