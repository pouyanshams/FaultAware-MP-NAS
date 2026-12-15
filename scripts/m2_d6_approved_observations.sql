-- Approved revision 3 key, for a single ledger with a verified, persisted sample plan.
-- Run the revision 3 integrity/reconciliation checks before aggregating these rows.
SELECT t.mode || '/' || t.ber AS condition_id,
       t.id AS trial_id,
       sample.value AS validation_sample_id,
       b.attempt AS committed_attempt,
       coalesce(o.status, 'unresolved') AS disposition,
       o.target, o.prediction, o.clean_prediction, o.output_sha256
FROM campaign AS c
CROSS JOIN trials AS t
CROSS JOIN json_each(c.metadata, '$.validation_ids') AS sample
LEFT JOIN batches AS b
       ON b.trial = t.id
      AND b.batch = CAST(sample.key AS INTEGER) / json_extract(c.metadata, '$.batch_size')
LEFT JOIN outcomes AS o ON o.attempt = b.attempt AND o.sample = sample.value;
