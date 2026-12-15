# D6 revision 3 methodology approval

The user approved the three statistical decisions in revision 3 with a mandatory clarification of the planned observation key. The approval applies to M2 Q1 seed 1. The original review and proposal retain their pre-approval text and hashes. The dated sequence is established by the separate user approval following the review. [Approval receipt](../results/week2-d6-revision3-approval/methodology-approval.json) · [Reviewed definitions and formulas](week2-d6-methodology-final-review.md)

The authoritative identity is **(condition_id, trial_id, validation_sample_id)**. The reporting projection represents the condition as the frozen fault mode, a slash, and the canonical decimal BER, for example `FM3/0.001`. The trial ID is its original SHA-256. The validation sample ID is its exact string from the ordered split. A repeat of the same example in a different trial is a distinct planned observation. A retry of the same triple retains its identity. The approved key identified 44,450 distinct planned observations in each of six conditions, 266,700 in total. [Projection](../scripts/m2_d6_approved_observations.sql) · [Identity audit](../results/week2-d6-revision3-approval/identity-check.json)

1. Finalization requires one reconciled disposition per planned triple. Only the atomically committed attempt contributes a prediction.
2. All ten trials appear in each condition. Report the equal-weight mean and sample SD of defined trial accuracies with contributing n, pooled conditional accuracy, and correct committed predictions divided by 44,450 for the operational rate.
3. FM2 identifies a planned injection by condition, trial, sample, tensor, flattened index and bit. FM3 identifies a persistent injection by condition, trial, tensor, flattened index and bit, with a null sample key. Durable evidence across attempts can establish application or a checked rejection. Incomplete evidence withholds the corresponding definitive rate. Recovery counts each distinct interrupted batch identity once.

The historical synthetic ledger yielded exactly one committed disposition for each of its 360 observation triples. The audit recomputed its original 5,832 injection IDs from their recorded components without drawing masks or executing inference.

## Dataset and execution status

A fresh local search found **0 of 4,077** required extracted paths. There were no raw per-path hashes to compare and no verified raw dataset fingerprint. Two archive candidates in Downloads also differed from the recorded official archive SHA-256. One was a 193-byte XML file. The download-manager file had the official logical length but a different SHA-256. The receipts distinguish these two archive mismatches from the missing extracted inputs. [Dataset verification attempt](../results/week2-d6-revision3-approval/dataset-discovery.json) · [Archive comparisons](../results/week2-d6-revision3-approval/local-archives.json)

The final read-only production preflight is pending an accessible official corpus with all required SHA-256 matches. Separate explicit production authorization is due only after that preflight. No production run was launched.
