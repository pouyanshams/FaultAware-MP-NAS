"""Read a consistent D6 ledger snapshot and publish a separate analysis artifact."""
import argparse
import gzip
import json
from pathlib import Path
import sqlite3
import statistics

from _bootstrap import ROOT
from m2_d6_accounting import check_attempt, reconcile_samples, sample_plan
from m2_fault_smoke import frozen_trials
from m2_d6_ledger import write_json_once


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def describe(values):
    values = [v for v in values if v is not None]
    return {"n": len(values), "mean": statistics.mean(values) if values else None,
            "sample_sd": statistics.stdev(values) if len(values) >= 2 else None}


def trial_record(db, trial, plan):
    batch_count = len(plan)
    scheduled = sum(map(len, plan))
    key = trial.digest.hex()
    attempts = db.execute("""
        SELECT a.id,a.batch,p.phase,p.details,a.sample_ids FROM attempts a LEFT JOIN phases p ON p.attempt=a.id
        WHERE a.trial=? ORDER BY a.id
    """, (key,))
    interrupted, attempted, checked_attempts = {}, set(), {}
    for attempt, batch, phase, details, ids in attempts:
        check_attempt(plan, batch, json.loads(ids))
        attempted.add(batch)
        if phase in ("interrupted", "execution_interruption"):
            interrupted[batch] = max(attempt, interrupted.get(batch, 0))
        if phase in ("inference_finished", "checked_rejection") and details:
            if diagnostic := json.loads(details).get("checked_error"):
                if diagnostic["sample"] is not None and diagnostic["sample"] not in plan[batch]:
                    raise ValueError("Attempt diagnostic outside planned batch")
                value = {"batch":batch, "diagnostic":diagnostic}
                if checked_attempts.setdefault(attempt, value) != value:
                    raise ValueError("Conflicting durable checked diagnostics")

    counts, missing, committed, diagnostics = reconcile_samples(db, key, plan)
    recovered = {batch for batch, selected_attempt in db.execute(
        "SELECT batch,attempt FROM batches WHERE trial=?", (key,))
        if batch in interrupted and selected_attempt > interrupted[batch]}
    if any(batch in committed and batch not in recovered for batch in interrupted):
        raise ValueError("Interruption history conflicts with terminal attempt order")
    for item in diagnostics:
        evidence = {"batch":item["batch"], "diagnostic":item["diagnostic"]}
        if checked_attempts.setdefault(item["attempt"], evidence) != evidence:
            raise ValueError("Conflicting durable checked diagnostics")
    for item in checked_attempts.values():
        item["scope"] = "batch" if item["diagnostic"]["sample"] is None else "sample"

    known, = db.execute("""
        SELECT count(*) FROM streams s JOIN injections i ON s.digest=i.stream WHERE s.trial=?
    """, (key,)).fetchone()
    applied, observations = db.execute("""
        SELECT count(DISTINCT ap.injection),count(*) FROM applications ap JOIN attempts a ON ap.attempt=a.id
        WHERE a.trial=?
    """, (key,)).fetchone()
    if db.execute("""
        SELECT 1 FROM applications ap JOIN attempts a ON a.id=ap.attempt
        JOIN injections i ON i.id=ap.injection JOIN streams s ON s.digest=i.stream
        WHERE a.trial=? AND (a.trial!=s.trial OR
            (s.sample IS NOT NULL AND s.sample NOT IN (SELECT value FROM json_each(a.sample_ids)))) LIMIT 1
    """, (key,)).fetchone():
        raise ValueError("Application belongs to a different trial or sample batch")
    seal = db.execute("SELECT result FROM trial_results WHERE trial=?", (key,)).fetchone()
    finished = bool(seal) and not missing
    result = json.loads(seal[0]) if seal else {}
    plan_complete = (finished and result.get("injection_plan_enumerated") is True
                     and result.get("affected_bits") == known)
    completed, correct = counts["completed"], counts["correct"]
    attributed = sum(d["scope"] == "sample" for d in diagnostics)
    if applied > known or completed > scheduled:
        raise ValueError("Ledger attribution, application or prediction counts do not reconcile")
    unknown = known - applied
    return {
        "trial_id": key, "mode": trial.mode, "ber": trial.ber, "trial_index": trial.trial_index,
        "finalized":finished, "terminal_marker_present":bool(seal),
        "unresolved_sample_ids":missing, "unresolved_samples":len(missing),
        "adjudicated_unavailable":scheduled-completed-len(missing),
        "other_documented_unavailable":counts["other_documented_unavailable"],
        "execution_status": "finalized" if finished else "unfinished" if attempted else "unstarted",
        "arithmetic_status": "checked_rejection_observed" if checked_attempts else "no_checked_rejection_observed",
        "prediction_status": "available" if completed == scheduled else "partial" if completed else "unavailable",
        "recovery_status": "no_confirmed_interruption" if not interrupted else
                           "recovered" if len(recovered) == len(interrupted) else "recovery_outstanding",
        "interrupted_batch_ids": sorted(interrupted), "recovered_batch_ids": sorted(recovered),
        "scheduled_batches": batch_count, "committed_batches": len(committed),
        "planned_samples": scheduled, "completed_predictions": completed,
        "correct_predictions": correct, "incorrect_predictions": completed-correct,
        "missing_outputs": scheduled-completed, "conditional_accuracy": ratio(correct,completed),
        "prediction_availability": ratio(completed,scheduled),
        "sample_attributed_rejections": counts["checked_arithmetic_rejection"], "batch_scoped_rejections": len(diagnostics)-attributed,
        "committed_checked_batches": len(diagnostics), "unattributed_batch_aborts": counts["batch_aborted"],
        "checked_attempts": [{"attempt":k, **v} for k,v in sorted(checked_attempts.items())],
        "terminal_diagnostics":diagnostics,
        "known_planned_ids":known, "plan_enumeration_complete":plan_complete,
        "unique_applied_ids":applied, "application_observations":observations,
        "known_ids_application_unknown":unknown,
        "verified_application_coverage":ratio(applied,known) if plan_complete else None,
        "application_rate":ratio(applied,known) if plan_complete and not unknown else None,
        "interrupted_batches":len(interrupted), "recovered_batches":len(recovered),
        "recovery_rate":ratio(len(recovered),len(interrupted)),
        "paired_decisions":counts["compared"], "changed_decisions":counts["changed"],
        "silent_decision_change_rate":ratio(counts["changed"],counts["compared"]),
    }


def condition_record(rows):
    if (len(rows) != 10 or len({r["trial_id"] for r in rows}) != 10
            or {r["trial_index"] for r in rows} != set(range(10))
            or len({(r["mode"], r["ber"], r["planned_samples"]) for r in rows}) != 1):
        raise ValueError("A D6 condition requires all ten scheduled trials")
    eligible = [r for r in rows if r["known_planned_ids"]]
    unresolved = [r for r in rows if not r["plan_enumeration_complete"] and not r["known_planned_ids"]]
    checked = sum(bool(r["checked_attempts"]) for r in eligible)
    unadjudicated = sum(not r["finalized"] for r in eligible)
    planned = sum(r["planned_samples"] for r in rows)
    correct = sum(r["correct_predictions"] for r in rows)
    completed = sum(r["completed_predictions"] for r in rows)
    finalized = all(r["finalized"] for r in rows)
    row_fields = ("trial_id","trial_index","planned_samples","completed_predictions","correct_predictions",
                  "incorrect_predictions","missing_outputs","adjudicated_unavailable","unresolved_samples",
                  "conditional_accuracy","finalized")
    fields = ("conditional_accuracy","prediction_availability","silent_decision_change_rate","recovery_rate",
              "application_rate","completed_predictions","correct_predictions","incorrect_predictions","missing_outputs",
              "sample_attributed_rejections","batch_scoped_rejections","unique_applied_ids","interrupted_batches",
              "recovered_batches")
    result = {
        "mode":rows[0]["mode"], "ber":rows[0]["ber"], "scheduled_trials":len(rows),
        "trial_ids":[r["trial_id"] for r in rows], "scheduled_samples":planned,
        "ten_trial_rows":[{k:r[k] for k in row_fields} for r in rows],
        "all_trials_finalized":finalized,
        "completed_unique_predictions":completed, "correct":correct, "incorrect":completed-correct,
        "unavailable_at_snapshot":planned-completed,
        "adjudicated_unavailable":sum(r["adjudicated_unavailable"] for r in rows),
        "unresolved_samples":sum(r["unresolved_samples"] for r in rows),
        "pooled_conditional_accuracy":ratio(correct,completed),
        "trial_statistics":{key:describe(r[key] for r in rows) for key in fields},
        "undefined_conditional_accuracy_trials":[r["trial_id"] for r in rows if r["conditional_accuracy"] is None],
        "secondary_operational_available_and_correct_rate":ratio(correct,planned),
        "operational_numerator":correct,
        "recovery_rate":ratio(sum(r["recovered_batches"] for r in rows),sum(r["interrupted_batches"] for r in rows)),
        "silent_decision_change_rate":ratio(sum(r["changed_decisions"] for r in rows),sum(r["paired_decisions"] for r in rows)),
    }
    result["unweighted_trial_conditional_accuracy"] = result["trial_statistics"]["conditional_accuracy"]
    if rows[0]["mode"] == "FM3":
        result["fm3_checked_arithmetic_rejection"] = {
            "name":"FM3 Checked-Arithmetic Rejection Rate", "confirmed_nonempty_trials":len(eligible),
            "trials_with_checked_rejection":checked, "unknown_mask_membership":len(unresolved),
            "unadjudicated_nonempty_trials":unadjudicated,
            "trials_with_sample_attributed_evidence":sum(any(a["scope"] == "sample" for a in r["checked_attempts"]) for r in eligible),
            "trials_with_batch_scoped_evidence":sum(any(a["scope"] == "batch" for a in r["checked_attempts"]) for r in eligible),
            "unfinalized_scheduled_trials":sum(not r["finalized"] for r in rows),
            "rate":ratio(checked,len(eligible)) if finalized and not unresolved else None,
        }
    return result


def analyze(path, validation_ids=None):
    with sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro", uri=True) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        campaign_id, metadata = db.execute("SELECT id,metadata FROM campaign").fetchone()
        metadata = json.loads(metadata)
        trials = frozen_trials(1)
        expected = [(t.digest.hex(), t.mode, t.ber, t.trial_index) for t in trials]
        if (set(db.execute("SELECT * FROM trials")) != set(expected)
                or metadata["identity"]["trial_sha256"] != [r[0] for r in expected]
                or metadata["identity"]["provenance"]["seed"] != 1):
            raise ValueError("Unexpected M2 Q1 seed or D6 trial identities")
        ids = metadata.get("validation_ids") if validation_ids is None else validation_ids
        if ids is None:
            manifest = ROOT / "manifests/week1/speech_commands/validation.json.gz"
            with gzip.open(manifest, "rt") as stream:
                ids = json.load(stream)
        plan = sample_plan(metadata, ids)
        rows = [trial_record(db,t,plan) for t in trials]
    conditions = [condition_record([r for r in rows if (r["mode"],r["ber"]) == key])
                  for key in dict.fromkeys((r["mode"],r["ber"]) for r in rows)]
    return {"analysis_version":3,"campaign_id":campaign_id,"checkpoint":metadata["identity"]["provenance"],
            "methodology_approval":"revision 3 proposal; user approval required","trials":rows,"conditions":conditions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--validation-ids", type=Path, help="Ordered JSON sample list for legacy fixture ledgers")
    args = parser.parse_args()
    write_json_once(args.output, analyze(args.ledger, json.loads(args.validation_ids.read_text()) if args.validation_ids else None))
