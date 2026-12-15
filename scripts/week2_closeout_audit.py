"""Reconcile private Week 2 receipts read-only. No model execution or D6 archive scan."""
import hashlib
import json
import math
import statistics
import tarfile
import zipfile
from pathlib import Path

import pyarrow.parquet as pq

from qat_campaign_summary import completed_rows
from tinyfault.datasets.common import file_hash
from tinyfault.evaluation.once import read_test_ledger
from tinyfault.tflm.selection import frozen_selection, median_validation_row


def read(path):
    return json.loads(Path(path).read_text())


def verify_refs(value):
    if isinstance(value, dict):
        if "path" in value and "sha256" in value:
            assert file_hash(value["path"]) == value["sha256"], value["path"]
        for item in value.values():
            verify_refs(item)
    elif isinstance(value, list):
        for item in value:
            verify_refs(item)


def manifest(path, base=None):
    rows = path.read_text().splitlines()
    for line in rows:
        digest, name = line.split("  ", 1)
        assert file_hash((base or path.parent) / name) == digest, name
    return len(rows)


def smoke(d6):
    root = Path("results/week2-d6-production-20261213/direct-retention")
    audit = read(root / "independent-reconciliation.json")
    core = read(root / "ledger-core-cross-check.json")
    faults = read(root / "fault-record-cross-check.json")
    report = read(root / "d6-execution/trial-report.json")
    terminal = read(root / "d6-execution/terminal.json")
    backup = read(root / "d6-production/backup.json")
    assert backup == audit["archive"] and backup["sha256"] == d6["archive_sha256"]
    assert backup["bytes"] == (root / "local-backup/campaign.tar.gz").stat().st_size == d6["archive_bytes"]
    assert (root / "local-backup/campaign.tar.gz.sha256").read_text().split()[0] == backup["sha256"]
    manifest(root / "execution-evidence.tar.gz.sha256")
    index = root / "d6-production/SHA256SUMS.txt"
    members = {n: h for h, n in (line.split("  ") for line in index.read_text().splitlines())}
    members[index.name] = file_hash(index)
    assert members == audit["members"] == d6["archive_member_sha256"] and len(members) == 7
    provenance = root / "d6-production/provenance.json"
    assert file_hash(provenance) == members[provenance.name]
    assert read(provenance)["methodology_approval"] == read(d6["adopted_methodology"]["path"])
    assert audit["analysis"] == report and report["analysis_version"] == 3
    assert terminal["archive_sealed"] and terminal["finalized_trials"] == core["verified_trial_ids"] == 60
    assert core["committed_batches"] == terminal["committed_batches"] == 2700
    assert core["sample_identities"] == 266700
    assert core["campaign_id"] == faults["campaign_id"] == report["campaign_id"] == d6["ledger_reconciliation"]["campaign_id"]
    assert audit["ledger"]["outcomes"] == d6["ledger_reconciliation"]["outcomes"]
    assert faults["totals"]["unique_applied_ids"] == audit["ledger"]["injections"] == 28455983
    assert faults["totals"]["application_observations"] == audit["ledger"]["applications"] == 28568095
    trials = {r["trial_id"]: r for r in report["trials"]}
    assert len(trials) == len(d6["trials"]) == len(set(r["trial_id"] for r in d6["trials"])) == 60
    assert set(trials) == set(d6["ledger_reconciliation"]["trial_ids"]) == set(faults["trials"])
    for row in d6["trials"]:
        tid = row["trial_id"]
        trial = trials[tid]
        assert all(trial[k] == row[k] for k in row.keys() & trial.keys())
        assert trial["finalized"] and trial["committed_batches"] == 45 and trial["unresolved_samples"] == 0
        assert trial["completed_predictions"] + trial["adjudicated_unavailable"] == 4445
        checked = core["verified_per_trial_outcomes"][tid]
        assert checked.get("completed", 0) == trial["completed_predictions"]
        assert checked.get("correct", 0) == trial["correct_predictions"]
        assert checked.get("checked_arithmetic_rejection", 0) + checked.get("batch_aborted", 0) == trial["adjudicated_unavailable"]
    for row in d6["conditions"]:
        group = [t for t in trials.values() if (t["mode"], t["ber"]) == (row["mode"], row["ber"])]
        assert len(group) == 10 and {t["trial_index"] for t in group} == set(range(10))
        total = sum(t["completed_predictions"] for t in group)
        hits = sum(t["correct_predictions"] for t in group)
        assert total == row["completed_unique_predictions"] and hits == row["correct"]
        assert row["pooled_conditional_accuracy"] == (hits / total if total else None)
        assert hits / 44450 == row["secondary_operational_available_and_correct_rate"]
        t = sum(r["inference_seconds"] for r in d6["trials"] if (r["mode"], r["ber"]) == (row["mode"], row["ber"]))
        assert math.isclose(t, row["inference_seconds"])
    print("D6 Revision 3: 60 trials, 2700 batches, 266700 dispositions, seven member receipts")


def initializers(base):
    inv = read(base / "provenance/initializer-inventory.json")
    fp = read("results/week1/campaign-audit.json")
    for item in inv["runs"]:
        row = fp[item["model"]]["per_seed"][item["seed"]]
        for name, digest in row["checkpoint_sha256"].items():
            if item["model"] == "M1":
                archive, member = item["source"].split(".tar.gz/")
                with tarfile.open(archive + ".tar.gz") as package:
                    with package.extractfile(member.replace("best.pt (archive member)", name)) as stream:
                        actual = hashlib.file_digest(stream, "sha256").hexdigest()
            else:
                actual = file_hash(Path(item["source"]).with_name(name))
            assert actual == digest
        assert item["fp32_best_sha256"] == row["checkpoint_sha256"]["best.pt"]
    for model in ("m1", "m2"):
        source = base / f"provenance/{model}-d5-source.zip"
        receipt = read(base / f"provenance/{model}-source-receipt.json")
        assert file_hash(source) == receipt["package_sha256"]
        with zipfile.ZipFile(source) as bundle:
            assert json.loads(bundle.read("FILES.json")) == receipt["files"]
            for name, digest in receipt["files"].items():
                assert hashlib.sha256(bundle.read(name)).hexdigest() == digest
    print("Week 1: 25 best and 25 last checkpoints. M1 and M2 source bundles verified.")
    return inv


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so all audit assertions are active")
    e = read("docs/week2-progress-evidence.json")
    assert file_hash("../week2-plan.md") == e["plan"]["sha256"]
    verify_refs(e)
    smoke(e["d6"])
    root = Path("results/week2-qat-production-20261211")
    assert manifest(Path("results/week1/SHA256SUMS.txt"), Path.cwd()) == 63
    d4 = Path("results/week2-d4-cpu-20261211")
    manifest(d4 / "source.sha256", Path.cwd())
    manifest(d4 / "SHA256SUMS.txt")
    manifest(root / "kaggle-v4/SHA256SUMS.txt")
    inv = initializers(root)
    slots = {(s["model"], s["profile"], s["seed"]): s for s in e["d5_seeds"]}
    assert len(slots) == len(e["d5_seeds"]) == 50
    assert set(slots) == {(m, p, i) for m in inv["models"] for p in ("Q1", "Q2") for i in range(5)}
    ref = {r["model_id"]: r for r in read(e["week1_summary"]["path"])}
    runner = Path("results/week2-d3-preliminary-20261211/tflm-reference")
    print("M1 frozen D3 selection", frozen_selection(Path.cwd(), "M1")[2])
    original_passes = verified_passes = completed = 0
    table = ["| Model | Profile | Completed | Reviewed D2 passes | FP32 | Validation ± SD | Test ± SD | Δ validation |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for c in e["d5_cohorts"]:
        m, p = c["model"], c["profile"]
        expected = [s for (model, profile, _), s in slots.items()
                    if (model, profile) == (m, p) and s["training_status"] == "complete"]
        campaign = Path(expected[0]["parquet"]["path"]).parents[5] if expected else root
        rows = completed_rows(campaign, Path(m, p))
        if m == "M2" and p == "Q1":
            assert manifest(campaign / "SHA256SUMS.txt") == 173
        assert len(rows) == c["completed"] == len(expected)
        assert {r["seed"] for r in rows} == {s["seed"] for s in expected}
        passed = 0
        for r in rows:
            seed = r["seed"]
            s = slots[m, p, seed]
            meta = json.loads(r["metadata_json"])
            profile = inv["models"][m]["profiles"][p]
            assert meta["config"]["qat"] == profile["quantization"] == s["qat"]
            assert meta["identity"]["config_sha256"] == profile["config_sha256"]
            assert r["config_sha256"] == profile["scientific_sha256"]
            for k in ("run_id", "validation_metric", "test_metric", "best_epoch", "split_sha256",
                      "preprocess_sha256", "source_sha256", "git_sha", "environment_id", "train_seconds"):
                assert r[k] == s[k], (m, p, seed, k)
            assert meta["best_checkpoint_sha256"] == s["best_sha256"]
            run = Path(s["parquet"]["path"]).parents[1]
            ledger = run / "checkpoints" / r["run_id"] / "test_evaluation.json"
            fields = ("config_sha256", "split_sha256", "test_split_sha256", "preprocess_sha256", "evaluation_backend")
            identity = {k: meta["identity"][k] for k in fields}
            identity.update(run_id=r["run_id"], best_epoch=r["best_epoch"], metric_name=r["metric_name"],
                            checkpoint_sha256=s["best_sha256"])
            assert read_test_ledger(ledger, identity) == r["test_metric"]
            original = read(run / "d2-agreement.json")
            assert all(original[k] == v for k, v in s["original_comparison"].items())
            record = read(s["d2"]["evidence"]["path"])
            proof = record.get("corrected", record)
            prov = record.get("checkpoint_provenance", record.get("provenance"))
            assert prov["qat_checkpoint_sha256"] == s["best_sha256"] and prov["seed"] == seed
            assert prov["initial_fp32_sha256"] == next(z["fp32_best_sha256"] for z in inv["runs"]
                                                      if (z["model"], z["seed"]) == (m, seed))
            assert proof.get("integer_metric", proof.get("integer_accuracy")) == r["validation_metric"]
            assert proof["samples"] == s["d2"]["samples"]
            diff = abs(proof["accuracy_delta"]) if m == "M2" else abs(proof["integer_metric"] - proof["qat_metric"])
            keys = ("reconstruction_agreement", "ranking_agreement") if m == "M3" else ("prediction_agreement",)
            raw_pass = (abs(original["integer_metric"] - original["qat_metric"]) <= .001
                        and all(original[k] >= .999 for k in keys))
            assert raw_pass == original["meets_d2"] == (s["archived_d2_status"] == "verified")
            original_passes += raw_pass
            completed += 1
            assert all(s["d2"][k] == proof[k] for k in keys) and diff == s["d2"]["absolute_metric_difference"]
            ok = diff <= .001 and all(proof[k] >= .999 for k in keys)
            assert ok == s["d2"]["meets_frozen_criteria"]
            passed += ok
        assert passed == c["d2_verified"]
        verified_passes += passed
        baseline = pq.read_table(ref[m]["input_parquet"]).to_pylist()
        assert len(baseline) == 5 and {z["seed"] for z in baseline} == set(range(5))
        fp32 = statistics.mean(z["validation_metric"] for z in baseline)
        assert math.isclose(fp32, c["week1_validation_mean"])
        prefix = f"| {m} | {p} | {len(rows)}/5 | {passed} | {fp32:.6f} |"
        if not rows:
            table.append(prefix + " — | — | — |")
            continue
        scores = []
        for split in ("validation", "test"):
            v = [r[split + "_metric"] for r in rows]
            assert math.isclose(statistics.mean(v), c[split]["mean"])
            assert math.isclose(statistics.stdev(v), c[split]["sample_sd"])
            scores.append(f"{statistics.mean(v):.6f} ± {statistics.stdev(v):.6f}")
        delta = statistics.mean(r["validation_metric"] for r in rows) - fp32
        assert math.isclose(delta, c["validation_delta_vs_fp32"], abs_tol=1e-14)
        table.append(f"{prefix} {scores[0]} | {scores[1]} | {delta:+.6f} |")
        if p == "Q1":
            d, = [v for v in e["trained_d3"] if v["model"] == m]
            path = Path(d["receipt"]["path"])
            manifest(path.parent / "SHA256SUMS.txt")
            parity = read(path)
            best = median_validation_row(rows)
            assert parity["bit_identical"] and parity["first_mismatch"] is None
            assert all(t["mismatch_count"] == 0 for t in parity["tensors"])
            assert parity["selected_units"] == 1000 and parity["samples"] == (340000 if m == "M3" else 1000)
            assert parity["selection_sha256"] == frozen_selection(Path.cwd(), m)[2]
            assert parity["runner_sha256"] == file_hash(runner)
            assert parity["model_sha256"] == file_hash(next(path.parent.glob("*.tflite")))
            assert best["seed"] == d["seed"] and best["best_epoch"] == d["epoch"]
            assert parity["provenance"]["qat_checkpoint_sha256"] == slots[m, p, best["seed"]]["best_sha256"]
    assert (completed, original_passes, verified_passes) == (39, 9, 38)
    print("\n".join(table))
    print("Reconciled 50 slots, 39 results and four trained parity receipts. D2 original 9, reviewed 38.")


if __name__ == "__main__":
    main()
