# D6 statistical methodology, revision 3

**Decision requested: approval of the analysis definitions for M2 Q1, training seed 1.** The proposal is pending. The independent raw-input prerequisite is also open. This review covers the six scheduled validation conditions, FM2 and FM3 at BER 0.00001, 0.0001 and 0.001. Each has ten original trial IDs and 4,445 planned validation samples per trial. The tests and example results below use synthetic CPU data. [Machine-readable proposal](../results/week2-d6-methodology-final-review/methodology-v3.json)

## Sample identity and recovery

The statistical unit is **(trial SHA-256, frozen validation sample ID)**. Each of the 4,445 exact UTF-8 sample IDs occurs once in the ordered split, including distinct generated silence IDs. All ten trials use that same list. Revision 3 verifies the ordered fingerprint and the counts before execution, stores the list in provenance, and checks the ordered membership of each attempt against its original batch. Counting attempt rows or accepting a matching total alone can misclassify a duplicate as a missing sample. [Ordered split](../manifests/week1/speech_commands/validation.json.gz) · [Verification evidence](../results/week2-d6-methodology-final-review/input-integrity.json)

An inference attempt that finishes records its candidate per-sample outcomes and output digests. Only the attempt named by the atomic commit for the original trial and batch supplies authoritative observations. That commit promotes the saved candidate rows and validates membership and dispositions in the same SQLite transaction. Recovery skips committed batches and replays uncommitted batches with the same ordered IDs. Earlier candidates, phases, diagnostics, and application observations stay attributable to their attempts. A correct prediction in an interrupted attempt earns no credit unless a committed outcome is correct. Conflicting committed identities stop analysis. [Ledger](../scripts/m2_d6_ledger.py) · [Reconciliation](../scripts/m2_d6_accounting.py)

**FINALIZED** requires a durable trial marker and exactly one reconciled disposition for every originally scheduled sample. The writer checks before sealing a trial, on reuse of a sealed result, and before export. The reporter checks independently. A marker with missing IDs produces an unfinished row listing those IDs. An inconsistent identity or contradictory recorded disposition is an integrity error.

| Reconciled disposition | Required evidence |
| --- | --- |
| Committed prediction | The selected attempt supplies target, predicted class, clean predicted class and output digest. It contributes one correct or incorrect prediction. |
| Sample-attributed checked rejection | The committed checked-arithmetic diagnostic names this exact stable ID. The sample has no output. |
| Batch-scoped unavailable output | A checked error aborts the batch. A diagnostic naming a neighbor leaves this sample without individual attribution. A diagnostic naming no sample remains batch-scoped for everyone. |
| Other documented unavailable outcome | The commit carries an explicit, nonempty reason for the affected stable ID and no prediction. A missing row or interrupted attempt cannot supply this disposition. |

A trial can finalize with zero predictions if all samples have evidenced unavailable dispositions. A snapshot can have zero predictions and thousands of unresolved identities. Both have undefined conditional accuracy. Only the first has a completed disposition record.

## Injection identity and checked rejections

The existing SHA-256 identity protocol is retained. Canonical JSON is compact UTF-8 with sorted object keys. The trial digest binds the training seed, trial index, fault model and canonical decimal BER. The D4 stream digest binds that trial digest to the sample key, stable target tensor tuple and purpose `flip`. The D6 injection digest hashes the existing domain prefix `tinyfault:d6:injection:v1` followed by a NUL byte, the raw campaign and stream digests, and canonical JSON of the zero-based flattened entry index and bit position. Attempt ID, execution order and batch index do not enter this digest. [D4 RNG](../src/tinyfault/faults/rng.py) · [D6 event sink](../scripts/m2_d6_ledger.py)

| Mode | Identity within a campaign |
| --- | --- |
| FM2 | Condition, trial ID, stable sample ID, target tensor, entry index and bit position. A flip of the same tensor bit for another sample has a different identity. |
| FM3 | Condition, trial ID, target tensor, entry index and bit position. The persistent stream uses the null sample key. Applications in different batches or retries retain the same identity. |

For FM2 the writer enumerates the planned sample/tensor masks before each batch executes. For FM3 it enumerates the persistent mask for the trial. The seal checks the sum of enumerated mask bit counts against distinct registered injection IDs. For a complete plan of size K, verified application coverage is A/K, where A counts distinct planned IDs with any durable application evidence across attempts. A registered ID without evidence has **unknown application**. Exact application rate is null with unknown applications, incomplete enumeration, or K=0. For an incomplete plan even coverage is null. Display known IDs, unique observed IDs, observation count and unknown count separately. Historical ledgers without the explicit enumeration seal can still support prediction statistics.

**FM3 Checked-Arithmetic Rejection Rate** uses the scheduled FM3 trials with a nonempty persistent mask as its denominator. Each eligible trial contributes one to the numerator if any attempt has a durable checked rejection. A later recovered prediction cannot erase that evidence. Show eligible trials with sample-attributed evidence and eligible trials with batch-scoped evidence separately. A trial can occur in both categories and still enters the numerator once. Withhold the definitive rate if any scheduled disposition is unresolved, any mask membership is unknown, or the eligible denominator is zero. These counts support a trial-level arithmetic observation. Bit-level detection and causal attribution cannot be estimated from it.

## Statistical formulas

For trial t, N=4,445, Pₜ is the count of unique committed predictions, Cₜ is correct and Iₜ=Pₜ−Cₜ is incorrect. Uₜ=N−Pₜ is unavailable **at the snapshot**. It is partitioned into adjudicated unavailable and unresolved IDs. A finalized trial has zero unresolved IDs. The read-only report includes all ten prespecified rows, these counts, conditional accuracy and the finalization flag for each condition. It gives the IDs of all trials with undefined conditional accuracy. Incomplete-condition summaries are provisional. [Reporter](../scripts/m2_d6_report.py)

| Statistic | Numerator and denominator | Undefined cases |
| --- | --- | --- |
| Trial conditional accuracy | aₜ = Cₜ/Pₜ | Pₜ=0 |
| A. Unweighted conditional accuracy | Sum of defined aₜ divided by n, the number of trials with Pₜ>0 | n=0 |
| Sample SD of conditional accuracy | Square root of Σ(aₜ−mean)²/(n−1), using the same n defined trials | n<2 |
| B. Pooled conditional accuracy | ΣCₜ / ΣPₜ, weighting each committed prediction equally | ΣPₜ=0 |
| C. Operational available-and-correct rate | ΣCₜ / **44,450** scheduled trial–sample pairs in a production condition | Denominator fixed, including zero-output trials |
| Silent decision change rate | Changed committed clean/faulty pairs / committed pairs | No pairs |
| Recovery rate | Distinct interrupted (trial ID, batch index) later committed / distinct interrupted (trial ID, batch index) | No confirmed interruption |

All undefined results serialize as JSON null. A defined zero remains zero. Report contributing n and sample SD with divisor n−1 for trial-level summaries. The pooled and operational statistics are ratios of counts, with no trial SD assigned to the pooled number. The two accuracy denominators answer different questions when output availability varies. For example, the golden test uses trials scoring 1/2 and 1/1. Their unweighted mean is 3/4 with n=2 and sample SD ≈0.353553. Pooled accuracy is 2/3.

## Synthetic verification

**All 212 repository CPU tests passed in 116.539 seconds.** The full run includes duplicate and foreign sample IDs, reordered retries, missing dispositions, zero-output trials, distinct injection identity, any-attempt rejection evidence, unknown applications, incomplete enumeration, different trial denominators, and fresh-process recovery. [Final CPU suite](../results/week2-d6-methodology-final-review/final-cpu-suite.log)

The recovered fixture retained **362** attempt-level sample records. Its **360** committed trial–sample dispositions comprise **282** predictions (280 correct and two incorrect), 39 sample-attributed checked rejections and 39 collateral unavailable outputs. All 60 trials finalized. Four interruptions affected three distinct batches, all three later committed. A read-only comparison matched every terminal sample status, class and output digest, all 5,832 injection identities, and all 17,321 application observations against the historical fixture. [Fixture comparison](../results/week2-d6-methodology-final-review/fixture-comparison.json) · [All ten rows per condition](../results/week2-d6-methodology-final-review/synthetic-trial-report.json)

Each **synthetic** condition scheduled 60 trial–sample pairs. The operational column below therefore uses 60. The frozen production denominator is 44,450.

| Mode | BER | Predictions | Correct | Incorrect | Unavailable | n | Trial mean | Sample SD | Pooled | Operational | FM3 rejection |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FM2 | 0.00001 | 60 | 59 | 1 | 0 | 10 | 0.983333 | 0.052705 | 0.983333 | 0.983333 | — |
| FM2 | 0.0001 | 60 | 60 | 0 | 0 | 10 | 1 | 0 | 1 | 1 | — |
| FM2 | 0.001 | 60 | 59 | 1 | 0 | 10 | 0.983333 | 0.052705 | 0.983333 | 0.983333 | — |
| FM3 | 0.00001 | 60 | 60 | 0 | 0 | 10 | 1 | 0 | 1 | 1 | 0 |
| FM3 | 0.0001 | 42 | 42 | 0 | 18 | 7 | 1 | 0 | 1 | 0.7 | 0.3 |
| FM3 | 0.001 | 0 | 0 | 0 | 60 | 0 | null | null | null | 0 | 1 |

The highest-BER synthetic FM3 condition illustrates the missingness convention. All ten trials finalized with zero output. The two conditional accuracies and their trial SD are undefined, the operational rate is 0/60, and the checked-rejection endpoint is 10/10.

The reporting CLI was exercised on both the archived and current fixture ledgers. A subprocess test also invokes it from outside the repository root. The sample-level SQL projection exposes selected attempt, disposition, adjudication scope and prediction availability. Revision 3 includes rows for unstarted planned identities. For a legacy ledger, the SQL view covers attempted batches and the reporter accepts an independently fingerprint-checked ordered ID list. [SQL projection](../scripts/m2_d6_sample_outcomes.sql) · [CPU accounting tests](../tests/test_m2_d6_report.py) · [Process recovery tests](../tests/test_m2_d6_recovery.py)

## Verification and outstanding decisions

The independently regenerated mode, canonical BER, trial index and digest of **all 60 trials** matched the original preflight table and both subsequent archived tables. The published validation list has **4,445 unique identities**, ordered SHA-256 `cd26fa8ec6c276fc5d2d0ed06801e08b8fca1643df6fa626124eca94cecd43a2`. The median checkpoint digest is `d788cf9d014438012d9b5a75774335890cacb38d52340083ef218196f6f8d14b`. The receipt audit checked all 173 original M2 archive members, 63 Week 1 publication entries, seven D4 source entries, eight trained D3 parity entries and the registered supplemental D2 files. The preparation and revision 2 receipts were checked before editing. Their old source bytes are also retained for reverification. [Integrity record and all 60 identities](../results/week2-d6-methodology-final-review/input-integrity.json)

The independent raw corpus check remains outstanding. At the recorded local candidate, 0 of 4,077 expected raw paths were present. Split and preprocessing fingerprints authenticate the published metadata. Production runtime, the extra FM2 mask-enumeration cost, and disk usage at the production event volume remain unmeasured. A process can die before its next durable evidence write. Conditional accuracy describes available predictions and can remain high when availability is low.

### Reproducing the audit

From the repository root, use the project CPU environment. The first two commands print verification results. The third writes the statistical report from the retained synthetic ledger to a new path. The reporter opens the input database read-only in one SQLite transaction.

```sh
PYTHON="$HOME/miniconda3/envs/mlenv/bin/python"
REVIEW=results/week2-d6-methodology-final-review
"$PYTHON" "$REVIEW/verify_inputs.py"
"$PYTHON" "$REVIEW/compare_fixtures.py"
"$PYTHON" scripts/m2_d6_report.py --ledger "$REVIEW/synthetic-recovery/campaign/ledger.sqlite3" --output /tmp/tinyfault-d6-revision3-synthetic-report.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PYTHON" -m unittest discover -s tests -v
```

### Decisions requiring explicit user approval

1. Adopt the original sample plan, atomic commit selection and four evidenced dispositions as the basis of trial finalization.
2. Adopt the three accuracy summaries, fixed operational denominator, undefined-value handling, and contributing-n/sample-SD conventions.
3. Adopt the injection evidence, any-attempt FM3 rejection endpoint and distinct interrupted-batch recovery rules, including withholding definitive rates where evidence is incomplete.

Approval of this statistical proposal and authorization to execute production are separate decisions. Execution also requires independent verification of the official raw inputs. For review, the proposal SHA-256 is `085491c3a169e0e655cf9063bc7fc8623fa5675e5b1cc0adcfbd60e3fd191acf`. [Review checksums](../results/week2-d6-methodology-final-review/SHA256SUMS.txt)
