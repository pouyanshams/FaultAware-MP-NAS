# Reproduce the published numerical summaries

From the repository root, use Python 3.11 or later and SHA-256 tooling. The verifier checks the trial matrix, deterministic fault identities, per-seed means and dispersion, both M4 aggregations, and the checkpoint-level D2 evidence counts.

```sh
python3 results/week2-m2-four-seed-fault-pilot/verify-publication.py
(cd results/week2-m2-four-seed-fault-pilot && shasum -a 256 -c SHA256SUMS.txt)
(cd results/week2-m2-m4-technical-closure && shasum -a 256 -c SHA256SUMS.txt)
```

The public CSVs preserve scientific values while omitting internal file locations and operational fields. Accuracy and Macro-F1 are fractions in the metric columns. Columns named `*_pp` or `*_pp_*` are percentage points. A positive drop equals clean minus faulty. Weight and bias use persistent FM3 masks, while activation uses transient FM2 masks. See the [fault protocol](methodology.md) and [word representation](../week2-m2-m4-technical-closure/quantized-representation-specification.md).

For a full inference replay, provision the original epoch-50 checkpoints and source snapshot plus the exact retained validation features and ordered 96-item fixtures. Those materials are outside this publication. Load frozen quantizer state, reproduce the clean reference, replay an all-zero mask per eligible role and then the ten deterministic mask trials per rate. Check pre- and post-fault logical words, compute confusion matrices on the fixed labels, and aggregate mask trials within each training seed before computing between-seed estimates. The public verifier reproduces the summary from published rows. It does not regenerate logits or make new held-out predictions.
