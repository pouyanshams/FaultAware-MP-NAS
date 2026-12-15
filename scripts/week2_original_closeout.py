"""Reconcile archived TinyFault Week 2 evidence without launching a model or writing to a run.
Run from the repository root with an unused output path. Requires the local campaign archives.
"""
import csv
import hashlib

import json
import math
from pathlib import Path
import statistics as stats
import sys
import tarfile
from collections import Counter

import pyarrow.parquet as pq

R = Path("results/week2-remediation-20261214")
S = Path("results/week2-m2-q2-s4-resume-20261214.EA3REZ")
D = Path("results/week2-d6-production-20261213/direct-retention")
files = {}


def sha(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected=None):
    path = Path(path)
    if str(path) not in files:
        with path.open("rb") as stream:
            files[str(path)] = sha(stream)
    if expected is not None and files[str(path)] != expected:
        raise ValueError(f"Digest mismatch for {path}")
    return files[str(path)]


def check(desc):
    return verify(desc["path"], desc["sha256"])


def read(path, lines=False):
    verify(path)
    text = Path(path).read_text()
    return list(map(json.loads, text.splitlines())) if lines else json.loads(text)


def gates(d):
    gap = abs(d["integer_metric"] - d["qat_metric"])
    assert gap == d["absolute_metric_difference"]
    keys = ["prediction_agreement"] if "prediction_agreement" in d else ["ranking_agreement", "reconstruction_agreement"]
    agreements = {k: d[k] for k in keys}
    if "prediction_agreement" in d:
        assert d["identical_predictions"] / d["samples"] == d["prediction_agreement"]
    else:
        assert d["matching_windows"] / d["windows"] == d["reconstruction_agreement"]
    passed = gap <= .001 and min(agreements.values()) >= .999
    assert passed == d["meets_d2"]
    return dict(**agreements, samples=d["samples"], gap=gap, passed=passed, qat=d["qat_metric"],
                integer=d["integer_metric"], matches=d.get("identical_predictions"))


def audit_row(a):
    m, q, seed = a["model"], a["profile"], a["seed"]
    line = dict(model=m, profile=q, seed=seed, status=a["training_status"], run_id=None)
    if a["checkpoints"] is None:
        assert m == "M1" and line["status"] == "no_run_found"
        return line
    best, last = (a["checkpoints"][k] for k in ("best", "last"))
    folder = Path(best["path"]).parent
    line.update(run_id=folder.name, best=check(best), last=check(last))
    partial = m == "M1"
    root = folder.parents[4] if partial else folder.parents[1]
    archive = a["backups"]["archive"]
    line.update(backup=check(archive))
    with tarfile.open(archive["path"], "r:gz") as tar:
        members = [x for x in tar if x.isfile()]
        assert len(set(x.name for x in members)) == len(members) == a["backups"]["members"]
        for x in members:
            assert (root / x.name).resolve().is_relative_to(root.resolve())
            with tar.extractfile(x) as stream:
                verify(root / x.name, sha(stream))
        line.update(backup_members=len(members))
    if partial:
        assert seed == 0 and q == "Q1" and not (folder / "test_evaluation.json").exists()
        return line
    path = root / "results/experiments.parquet"
    verify(path)
    row, = pq.read_table(path).to_pylist()
    assert row == read(root / "result.json")
    assert (row["status"], row["model_id"], row["run_id"], row["seed"]) == ("complete", m, folder.name, seed)
    assert row["validation_metric"] == a["validation_metric"] and row["test_metric"] == a["test_metric"]
    ledger = read(folder / "test_evaluation.json")
    assert ledger["metric"] == row["test_metric"] and ledger["status"] == "complete"
    assert ledger["identity"]["checkpoint_sha256"] == line["best"] == a["selected_checkpoint"]["sha256"]
    assert ledger["identity"]["run_id"] == row["run_id"]
    cfg = json.loads(row["metadata_json"])["config"]
    assert cfg["qat"] == dict(weight_bits=8 if q == "Q1" else 4, activation_bits=8,
                               weight_overrides={}, activation_overrides={})
    tr = cfg["training"]
    assert (tr["epochs"], tr["batch_size"]) == {"M2":(10,100),"M3":(20,512),"M4":(20,64),"M5":(15,256)}[m]
    assert tr["optimizer"]["name"] == "adam" and tr["optimizer"]["lr"] == .0001
    assert tr["scheduler"]["name"] == "constant" and tr["gradient_clipping"] is None
    d = read(root / "d2-agreement.json")
    original = gates(d)
    assert original["passed"] == a["d2"]["original_meets_d2"]
    assert d["provenance"]["qat_checkpoint_sha256"] == line["best"] and d["integer_metric"] == row["validation_metric"]
    source = a["d2"]["evidence"]
    check(source)
    if m == "M2":
        x = a["shared_validation"]
        assert x["checkpoint_provenance"]["qat_checkpoint_sha256"] == line["best"]
        assert x["integer_accuracy"] == d["integer_metric"] and x["accuracy_delta"] == 0 and x["prediction_agreement"] == 1
        reviewed = dict(passed=True, gap=0, prediction_agreement=1, samples=x["samples"])
        if x.get("evidence"):
            check(x["evidence"])
    elif "cross_regression" in a:
        x = read(source["path"])
        assert x["checkpoint_sha256"] == line["best"] and x["corrected"] == a["cross_regression"]["corrected"]
        reviewed = gates(x["corrected"])
        assert reviewed["integer"] == original["integer"]
    else:
        reviewed = None
    line.update(original=original, supplemental=reviewed, parquet=str(path),
                ledger_sha256=verify(folder / "test_evaluation.json"), original_d2=str(root / "d2-agreement.json"),
                trained_from=d["provenance"]["initial_fp32_sha256"], **{k: row[k] for k in
                ("best_epoch","validation_metric","test_metric","device","train_seconds","metric_name","config_sha256")})
    return line


def aggregate(rows, base):
    data = []
    for fp in base:
        m = fp["model_id"]
        verify(fp["input_parquet"])
        floats = pq.read_table(fp["input_parquet"]).to_pylist()
        f = {a["seed"]:a["validation_metric"] for a in floats if a["status"] == "complete"}
        assert len(f) == 5 and math.isclose(stats.mean(f.values()),fp["validation_mean"],abs_tol=1e-14)
        for q in ["Q1","Q2"]:
            group = [a for a in rows if a["model"] == m and a["profile"] == q and a["status"] == "complete"]
            entry = dict(model=m,profile=q,n=len(group),fp32=stats.mean(f.values()),fp32_sd=stats.stdev(f.values()),
                         validation=None,sd=None,delta=None,quality="BLOCKED",test=None,original=0,reviewed=0)
            if group:
                assert len(group)==5
                values = [a["validation_metric"] for a in group]
                delta = stats.mean(values)-entry["fp32"]
                entry.update(validation=stats.mean(values),sd=stats.stdev(values),delta=delta,
                             quality="report only" if q=="Q2" else "PASS" if delta>=-.01 else "FAIL",
                             test=stats.mean(a["test_metric"] for a in group),
                             paired=[a["validation_metric"]-f[a["seed"]] for a in group],
                             original=sum(a["original"]["passed"] for a in group),
                             reviewed=sum((a["supplemental"] or a["original"])["passed"] for a in group))
            data.append(entry)
    return data


def parity(rows, data):
    for e in data:
        check(e["receipt"])
        p = Path(e["receipt"]["path"])
        d = read(p)
        artifact, = p.parent.glob("*.tflite")
        verify(artifact, d["model_sha256"])
        verify("results/week2-d3-preliminary-20261211/tflm-reference", d["runner_sha256"])
        cohort = [a for a in rows if a["model"]==e["model"] and a["profile"]=="Q1"]
        median = sorted(cohort,key=lambda a:a["validation_metric"])[2]
        assert median["best"] == e["d2_checkpoint_sha256"] == d["provenance"]["qat_checkpoint_sha256"]
        assert d["bit_identical"] and d["first_mismatch"] is None and d["selected_units"] == 1000
        assert median["seed"] == e["seed"] and d["selection_sha256"] == e["selection_sha256"]
    return data


def pilot(h):
    for k in ["source_report","archived_trial_report"]:
        check(h[k])
    reconciliation = read(D/"independent-reconciliation.json")
    assert reconciliation["archive"]["sha256"]==h["archive_sha256"]
    assert (D/"local-backup/campaign.tar.gz").stat().st_size==reconciliation["archive"]["bytes"]
    for file in ("local-backup/campaign.tar.gz","execution-evidence.tar.gz"):
        receipt=D/(file+".sha256")
        verify(receipt)
        verify(D/file,receipt.read_text().split()[0])
    trials=h["trials"]
    assert len(trials)==len({t["trial_id"] for t in trials})==60
    assert all(t["finalized"] and not t["unresolved_samples"] and t["committed_batches"]==45 for t in trials)
    for c in h["conditions"]:
        records=[t for t in trials if (t["mode"],t["ber"])==(c["mode"],c["ber"])]
        assert len(records)==10
        for key,dest in [("completed_predictions","completed_unique_predictions"),("correct_predictions","correct"),
                         ("planned_samples","scheduled_samples"),("adjudicated_unavailable","adjudicated_unavailable")]:
            assert sum(t[key] for t in records)==c[dest]
    timed=sum(c["inference_seconds"] for c in h["conditions"])
    rest=h["runner_elapsed_seconds"]-timed
    slow=min(c["attempted_samples_per_timed_second"] for c in h["conditions"])
    terminal, = S.glob("mac/*/terminal.json")
    resume=read(S/"session.json")
    overhead=resume["quota_seconds"]-read(terminal)["elapsed_seconds"]
    first=read("results/week2-m2-q2-s4-20261214.QyCdOK/authorized/seed4-partial-receipt.json")
    assert first["quota_seconds_before"]==0 and float(first["quota_seconds_after"][:-1])==resume["quota_before"]
    return dict(conditions=h["conditions"],clean=h["clean"]["accuracy"],trials=60,batches=2700,
                dispositions=h["ledger_reconciliation"]["outcomes"],archive=h["archive_sha256"],
                runner_seconds=h["runner_elapsed_seconds"],timed=timed,other=rest,
                scenario=dict(workload="M2 Q1 5 seeds x FM2/FM3 x 3 BER x 10 trials x 4445 validation inputs",
                    scheduled=1333500,assumptions="same pilot mix, serial, fixed non-batch seconds per seed",
                    overhead_proxy_seconds_per_session=overhead,
                    hours_by_timed_speedup={str(x):5*(overhead+rest+timed/x)/3600 for x in (.5,1,2)},
                    stress_hours_slowest_no_shortcuts=5*(overhead+rest+266700*2/slow)/3600))


def main(out):
    if not __debug__:
        raise RuntimeError("Enable assertions for closeout verification")
    plan=verify("../week2-plan.md","92dd4c33839fbd26cb8c0c8fe369dd6ccf0a3fd7245a268a968d0713951bc9b3")
    old=read("docs/week2-progress-evidence.json")
    matrix=read(S/"updated-50-run-matrix.json")
    assert len(matrix)==len({(a["model"],a["profile"],a["seed"]) for a in matrix})==50
    rows=[audit_row(a) for a in matrix]
    complete=[a for a in rows if a["status"]=="complete"]
    assert len(complete)==len({a["run_id"] for a in complete})==40
    table=aggregate(rows,read("results/week1/summary.json"))
    assert [sum(a[k] for a in table) for k in ("original","reviewed")]==[9,39]
    print("Verified 40 production Parquets, 41 backup archives and original D2 gates")
    d3=parity(rows,old["trained_d3"])
    d6=pilot(old["d6"])
    for a in old["closeout"]["session_console_times_not_billing"]:
        check(a["receipt"])
    session=read(S/"session.json")
    quota=read(R/"quota.json")["gpu_quota"]
    assert float(quota["time_used"][:-1])==session["quota_after"]==4038.409
    gpu=dict(earlier_console_hours=old["closeout"]["console_hours"],actual_prior_billing=None,
             seed4_first_s=session["quota_before"],seed4_resume_s=session["quota_seconds"],
             quota_verified_seconds=session["quota_after"],quota_snapshot=quota,
             m2_engine_seconds=sum(a["train_seconds"] for a in complete if a["device"]=="cuda"),
             this_task_gpu_seconds=0,authorized_max_hours=11)
    impact=read(R/"impact.jsonl",True)
    probes=read(R/"all-folds.jsonl",True)
    assert len(impact)==20 and len(probes)==25
    d1={}
    for m in ("M1","M2","M3","M4","M5"):
        fold=[a for a in probes if a["model"]==m]
        real=[a["probes"].get("real_validation_expanded",a["probes"].get("real_validation")) for a in fold]
        whole=[a for a in impact if a["model"]==m]
        estimates=[a["error"] for a in whole] if whole else [a["native"] for a in real]
        peak=max(a["max_abs"] for a in estimates)
        d1[m]=dict(original_probe_max=max(a["native"]["max_abs"] for a in real),
           wide_probe_max=max(a["wide"]["max_abs"] for a in real),full_max=peak,
           full_mean=sum(a["mean_abs"]*a["samples"] for a in estimates)/sum(a["samples"] for a in estimates),
           strict="PASS" if peak<=1e-5 else "FAIL",
           disposition={"M3":"FAIL","M4":"PASS"}.get(m,"ACCEPTABLE WITH DEVIATION"),
           changes=None if m=="M3" else sum(a["prediction_changes"] for a in whole) if whole else sum(a["classifier_changes"] for a in real),
           units=sum(a["n"] for a in whole) if whole else sum(a["classifier_n"] for a in real),
           weight_code_sensitivity={k:dict(sum((Counter(c[k]) for a in fold for c in a["coeff"]),Counter())) for k in ("8","4")})
    quality=read("results/week2-remaining-issues-investigation/investigation.json")["m3_m5_quality"]
    for m in ("M3","M5"):
        group=[a for a in impact if a["model"]==m]
        q=quality[m+"-Q1"]
        q["diagnostic_mean"]={k:stats.mean(a[k]["metric"] for a in group) for k in ("fp32","fold","latent","w8_only")}
        for a,b in zip(group,q["runs"],strict=True):
            assert a["seed"]==b["seed"] and math.isclose(a["fp32"]["metric"],b["fp32_validation"],abs_tol=1e-14)
    d2={}
    for name in ("M2-Q1-1","M2-Q2-4","M4-Q1-1"):
        v=read(R/(name+".json"))
        v["first_changed_prediction"]=dict(Counter(next(k for k,y in c["integer_prefix_then_float"].items()
            if y!=c["legacy"]) for c in v["cases"]))
        d2[name]=v
    stability=read(R/"stability.json")
    assert stability["outcome"]=="FAIL validation collapse" and stability["step"]==352
    steps=read(R/"steps.jsonl",True)
    prev=read("results/week2-m1-d6-readiness/initial-original-trace.jsonl",True)[1:]
    assert len(steps)==352 and len(prev)==48 and all(x["loss"]==y["cpu_loss_before_update"] for x,y in zip(steps,prev))
    stability["peak_grad_step"],stability["peak_grad"]=max(((x["step"],x["gradient"]) for x in steps),key=lambda p:p[1])
    stability["peak_range_multiple"]=max(t["max_range_multiple"] for a in steps for t in a["layers"].values())
    stability["old_vjp"]=read("results/week2-m1-d6-readiness/m1-root-cause.json")
    for path in ("src/tinyfault/qat/model.py","src/tinyfault/qat/quantizers.py","src/tinyfault/qat/deployment.py",
                 "src/tinyfault/integer/arithmetic.py","src/tinyfault/integer/operators.py","src/tinyfault/models/reference.py",
                 "results/week2-d4-cpu-20261211/source.sha256","results/week2-d4-cpu-20261211/SHA256SUMS.txt",
                 "results/week2-d1-folding-resolution/SHA256SUMS.txt",S/"SHA256SUMS.txt",
                 "results/week2-m2-q2-s4-20261214.QyCdOK/authorized/session.json",
                 "results/week2-m2-q2-s4-20261214.QyCdOK/kaggle-preflight.json",
                 "results/week2-closeout-20261213/witness/M4.json","docs/week2-d5-production-results.md"):
        verify(path)
    tests={}
    for k in ("qat-tests","integer-tests","deploy-tests","goldens"):
        log=R/(k+".log")
        verify(log)
        assert log.read_text().strip().endswith("OK")
        tests[k]=int(log.read_text().split("Ran ")[-1].split()[0])
    summary=dict(date="2026-12-14",plan=plan,week_complete=False,
        status=dict(D1="FAIL",D2="FAIL",D3="BLOCKED",D4="PASS",D5="FAIL",D6="PASS",D7="ACCEPTABLE WITH DEVIATION"),
        thresholds=dict(folding_max=1e-5,d2_min=.999,d2_gap_max=.001,q1_max_loss=.01,q2_max_loss=None),
        deviations=dict(M4_Q1_1="Original D2 FAIL. ACCEPTABLE WITH DEVIATION for validation impact only.",
                        M2_Q2_4="Original D2 FAIL. Deferred open issue.",
                        D7="Billing unavailable before quota refresh. Wall time reported separately."),
        decision="Stop M1 after failed CPU gate. No production, comparator or recipe substitution.",
        completed=len(complete),slots=rows,cohorts=table,preflight=stability,folding=d1,
        original_d2_passes=9,reviewed_d2_passes=39,oracle=d2,trained_parity=d3,d4=old["d4_unit_statistics"],
        quality=quality,pilot=d6,gpu=gpu,tests=tests,evidence_sha256=files)
    out.mkdir(exist_ok=False)
    with (out/"evidence.json").open("x") as stream:
        json.dump(summary,stream,indent=2,allow_nan=False)
    with (out/"aggregates.csv").open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=[k for k in table[0] if k!="paired"],extrasaction="ignore")
        writer.writeheader()
        writer.writerows(table)
    print("Verified",len(files),"source hashes and wrote evidence to",out)


if __name__=="__main__":
    main(Path(sys.argv[1]))
