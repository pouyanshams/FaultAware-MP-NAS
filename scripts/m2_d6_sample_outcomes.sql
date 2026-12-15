-- Revision 3 projection. Use after the reporter validates the original plan and terminal ownership.
-- For historical ledgers without persisted validation_ids, this view covers attempted batches only.
WITH known_batches AS (
    SELECT trial, batch, min(id) AS first_attempt FROM attempts GROUP BY trial, batch
), planned AS (
    SELECT t.id AS trial, CAST(ids.key AS INTEGER) / json_extract(c.metadata,'$.batch_size') AS batch,
           ids.value AS sample
    FROM campaign c CROSS JOIN trials t JOIN json_each(c.metadata,'$.validation_ids') ids
    UNION ALL
    SELECT k.trial,k.batch,ids.value FROM known_batches k JOIN attempts a ON a.id=k.first_attempt
    JOIN json_each(a.sample_ids) ids
    WHERE NOT EXISTS (SELECT 1 FROM campaign WHERE json_type(metadata,'$.validation_ids')='array')
), interruptions AS (
    SELECT a.trial,a.batch,max(a.id) AS last_interrupted FROM attempts a JOIN phases p ON p.attempt=a.id
    WHERE p.phase IN ('interrupted','execution_interruption') GROUP BY a.trial,a.batch
)
SELECT p.trial,p.batch,p.sample AS sample_id,b.attempt AS selected_attempt,
       CASE WHEN b.attempt IS NULL THEN 'uncommitted' ELSE 'committed' END AS execution_status,
       coalesce(json_extract(b.result,'$.state'),'unknown') AS batch_state,
       json_extract(b.result,'$.diagnostic.sample') AS batch_diagnostic_sample,
       coalesce(o.status,'unresolved') AS disposition,
       (SELECT value FROM json_each(b.result,'$.unavailable_reasons') WHERE key=p.sample) AS unavailable_reason,
       o.prediction IS NOT NULL AS prediction_available,
       CASE WHEN i.last_interrupted IS NULL THEN 'no_confirmed_interruption'
            WHEN b.attempt>i.last_interrupted THEN 'recovered' ELSE 'recovery_outstanding' END AS recovery_status,
       o.prediction,o.target,o.clean_prediction,o.output_sha256
FROM planned p
LEFT JOIN batches b ON b.trial=p.trial AND b.batch=p.batch
LEFT JOIN outcomes o ON o.attempt=b.attempt AND o.sample=p.sample
LEFT JOIN interruptions i ON i.trial=p.trial AND i.batch=p.batch;
