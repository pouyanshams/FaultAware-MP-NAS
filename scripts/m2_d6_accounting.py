"""Reconcile durable D6 observations with the independently bound ordered sample plan."""
from collections import Counter
import json

from tinyfault.datasets.common import fingerprint


def sample_plan(metadata, ids):
    if (not isinstance(ids, (list, tuple)) or not ids or
            any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids)):
        raise ValueError("Expected a nonempty ordered plan of unique stable sample IDs")
    sha = fingerprint(ids)
    raw = metadata["raw"]
    if (len(ids) != raw["validation_examples"] or
            sha != raw["validation_ids_sha256"] or sha != metadata["identity"]["validation_ids_sha256"]):
        raise ValueError("Validation plan differs from its frozen count or fingerprint")
    size = metadata["batch_size"]
    if type(size) is not int or size < 1:
        raise ValueError("Invalid planned batch size")
    batches = tuple(tuple(ids[i:i+size]) for i in range(0, len(ids), size))
    if len(batches) != metadata["batch_count"]:
        raise ValueError("Frozen sample plan and batch count disagree")
    return batches


def check_attempt(plan, batch, ids):
    if not 0 <= batch < len(plan) or tuple(ids) != plan[batch]:
        raise ValueError("Attempt IDs differ from their original planned batch")


def reconcile_samples(db, key, plan, batch_index=None):
    counts = Counter()
    accounted = set()
    diagnostics = []
    committed = set()
    query = """
        SELECT b.batch,b.attempt,b.result,a.trial,a.batch,a.sample_ids
        FROM batches b LEFT JOIN attempts a ON b.attempt=a.id WHERE b.trial=?
    """
    params = (key,)
    if batch_index is not None:
        query += " AND b.batch=?"
        params = (key, batch_index)
    for batch, attempt, result, owner, index, ids in db.execute(query + " ORDER BY b.batch", params):
        if (owner, index) != (key, batch):
            raise ValueError("Commit references a different trial or batch")
        check_attempt(plan, batch, json.loads(ids))
        committed.add(batch)
        expected = set(plan[batch])
        result = json.loads(result)
        state = result["state"]
        if state not in ("checked_arithmetic_rejection", "completed", "other_documented_unavailable"):
            raise ValueError("Unknown committed batch state")
        diagnostic = result.get("diagnostic")
        rejected = None
        if state == "checked_arithmetic_rejection":
            rejected = diagnostic["sample"]
            if rejected is not None and rejected not in expected:
                raise ValueError("Diagnostic sample is outside its frozen batch")
            diagnostics.append({"batch":batch, "attempt":attempt,
                                "scope":"batch" if rejected is None else "sample", "diagnostic":diagnostic})
        elif diagnostic is not None:
            raise ValueError("Unexpected diagnostic for committed batch")
        for sample, status, target, pred, clean, sha in db.execute("""
            SELECT sample,status,target,prediction,clean_prediction,output_sha256 FROM outcomes WHERE attempt=?
        """, (attempt,)):
            if sample not in expected or sample in accounted:
                raise ValueError("Duplicate or out-of-plan committed sample ID")
            if status == "completed":
                if state != "completed" or any(type(i) is not int for i in (target, pred, clean)) or not sha:
                    raise ValueError("Incomplete or inconsistent committed prediction")
                counts.update(correct=int(pred == target), compared=1, changed=int(pred != clean))
            else:
                if any(i is not None for i in (pred, clean, sha)):
                    raise ValueError("Unavailable outcome has prediction evidence")
                if state == "checked_arithmetic_rejection":
                    wanted = "checked_arithmetic_rejection" if sample == rejected else "batch_aborted"
                    if status != wanted:
                        raise ValueError("Disposition conflicts with checked diagnostic scope")
                elif state == "other_documented_unavailable" and status == state:
                    reason = result.get("unavailable_reasons", {}).get(sample)
                    if not isinstance(reason, str) or not reason.strip():
                        raise ValueError("Other unavailable disposition requires a documented sample reason")
                else:
                    raise ValueError("Unavailable disposition lacks batch evidence")
            counts[status] += 1
            accounted.add(sample)
    inspected = plan if batch_index is None else (plan[batch_index],)
    missing = [sample for batch in inspected for sample in batch if sample not in accounted]
    return counts, missing, committed, diagnostics
