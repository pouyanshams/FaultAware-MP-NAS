"""Recompute the scientific release tables from saved rows, without inference."""
import csv
import json
import math
from collections import defaultdict
from decimal import Decimal
from itertools import product
from pathlib import Path
from statistics import mean, stdev

RELEASE = Path(__file__).resolve().parents[1] / "results/week2-five-seed"
PAIRING = dict(zip((42, 256, 512, 1024, 2027), range(5), strict=True))
PROFILES = {
    f"{family}{bits}": tuple(bits if family in (axis, "Joint") else 32 for axis in "WAB")
    for family in ("W", "A", "B", "Joint")
    for bits in (4, 8, 12, 16)
}
BERS = tuple(map(Decimal, ("1e-5", "1e-4", "1e-3")))
MODELS = ("M2", "M4")
METRICS = tuple(product(("validation", "test"), ("accuracy", "macro_f1")))
T95 = 2.7764451051977987


def rows(name):
    with (RELEASE / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, context):
    if not condition:
        raise ValueError(f"Release verification failed for {context}")


def close(actual, expected, context):
    require(math.isclose(float(actual), expected, rel_tol=1e-10, abs_tol=1e-10), context)


def indexed(records, key):
    result = {}
    for row in records:
        identity = key(row)
        require(identity not in result, ("duplicate", identity))
        result[identity] = row
    return result


def stats(row, values, context, prefix=""):
    mu, sd = mean(values), stdev(values)
    half_width = T95 * sd / math.sqrt(len(values))
    for field, value in (
        ("mean", mu), ("sample_sd", sd), ("ci95_low", mu - half_width),
        ("ci95_high", mu + half_width),
    ):
        close(row[prefix + field], value, (context, prefix + field))


def run_key(row, seed_key):
    return row["model"], row["profile"], int(row[seed_key])


def fault_key(row):
    return row["model"], row["profile"], row["role"], Decimal(row["ber"])


def verify_qat(expected):
    qat = indexed(rows("qat-per-seed"), lambda r: run_key(r, "qat_seed"))
    require(qat.keys() == expected, "QAT coverage")
    for key, row in qat.items():
        model, profile, seed = key
        require(int(row["epoch"]) == 50 and int(row["fp32_initializer_seed"]) == PAIRING[seed], key)
        require(tuple(int(row[a]) for a in "WAB") == PROFILES[profile], key)
        require((int(row["validation_samples"]), int(row["test_samples"])) ==
                {"M2": (4445, 4890), "M4": (1453, 2947)}[model], key)

    fp32 = indexed(rows("fp32-per-seed"),
                   lambda r: (r["model"], r["split"], r["metric"], int(r["qat_seed"])))
    for key, row in fp32.items():
        require(int(row["fp32_initializer_seed"]) == PAIRING[key[-1]], key)

    for row in rows("fp32-summary"):
        key = row["model"], row["split"], row["metric"]
        values = [float(fp32[*key, s]["value"]) for s in PAIRING]
        require(int(row["n"]) == len(values), key)
        stats(row, values, key)

    aggregates = indexed(rows("qat-summary"),
                         lambda r: (r["cohort"], r["model"], r["profile"], r["split"], r["metric"]))
    paired = indexed([r for r in rows("qat-minus-fp32") if r["unit"] == "qat_minus_fp32_pp"],
                     lambda r: (r["cohort"], r["model"], r["profile"], r["split"], r["metric"]))
    for m, p, (split, metric) in product(MODELS, PROFILES, METRICS):
        key = "full_model", m, p, split, metric
        values = [float(qat[m, p, s][f"{split}_{metric}"]) for s in PAIRING]
        require(int(aggregates[key]["n"]) == len(values), key)
        stats(aggregates[key], values, key)
        if (m, split, metric, 42) in fp32:
            deltas = [100 * (value - float(fp32[m, split, metric, s]["value"]))
                      for s, value in zip(PAIRING, values, strict=True)]
            stats(paired[key], deltas, key)


def verify_d2(expected):
    d2 = indexed(rows("d2-validation"), lambda r: run_key(r, "seed"))
    require(d2.keys() == expected, "D2 coverage")
    for key, row in d2.items():
        agreement = int(row["matches"]) / int(row["n"])
        require(agreement >= .999 and abs(float(row["primary_gap_pp"])) <= .1, key)
        close(row["agreement"], agreement, key)
    require(sum(int(r["matches"]) for r in d2.values()) == 471837, "D2 decisions")
    require(sum(int(r["n"]) for r in d2.values()) == 471840, "D2 examples")
    j16 = [r for (_, p, _), r in d2.items() if p == "Joint16"]
    require(len(j16) == 10 and all(
        r["joint_int32_safe"] == "False" and int(r["joint_max_accum_bound"]) > 2**31 - 1
        for r in j16), "Joint16 bounds")


def verify_faults():
    conditions = {
        (m, p, role, ber) for m, (p, widths), ber in product(MODELS, PROFILES.items(), BERS)
        for role, width in zip("WAB", widths, strict=True) if width != 32
    }
    trials = indexed(rows("fault-per-trial"), lambda r: (*fault_key(r), int(r["seed"]), int(r["trial"])))
    require(trials.keys() == {(*k, s, t) for k, s, t in product(conditions, PAIRING, range(10))},
            "fault trial coverage")
    require(len(trials) == 7200, "fault trial count")

    metrics = ("clean_accuracy", "faulty_accuracy", "clean_macro_f1", "faulty_macro_f1",
               "accuracy_drop_pp", "macro_f1_drop_pp")
    totals = dict.fromkeys(("planned", "available", "unavailable", "checked_error"), 0)
    groups = defaultdict(list)
    for key, row in trials.items():
        require(row["mode"] == ("FM2" if row["role"] == "A" else "FM3"), key)
        require(0 <= int(row["flips"]) <= int(row["eligible_bits"]), key)
        require(int(row["planned"]) == 96 and
                int(row["available"]) + int(row["unavailable"]) == 96, key)
        for metric in ("accuracy", "macro_f1"):
            close(row[f"{metric}_drop_pp"],
                  100 * (float(row[f"clean_{metric}"]) - float(row[f"faulty_{metric}"])), key)
        for field in totals:
            totals[field] += int(row[field])
        groups[key[:-1]].append(row)
    require(totals == dict(planned=691200, available=691200, unavailable=0, checked_error=0), totals)

    per_seed = indexed(rows("fault-per-seed"), lambda r: (*fault_key(r), int(r["seed"])))
    summary = indexed(rows("fault-summary"), lambda r: (r["scope"], *fault_key(r)))
    require(per_seed.keys() == groups.keys(), "fault per-seed coverage")
    require(summary.keys() == {(s,*k) for s,k in product(("full", "matched"), conditions)},
            "fault summary coverage")
    for key, records in groups.items():
        for metric in metrics:
            values = [float(r[metric]) for r in records]
            close(per_seed[key][metric], mean(values), (key, metric))
            close(per_seed[key][f"{metric}_trial_sd"], stdev(values), (key, metric))
    for condition in sorted(conditions):
        for scope in ("full", "matched"):
            row = summary[scope, *condition]
            require(int(row["n"]) == 5, (scope, condition))
            for metric in metrics:
                values = [float(per_seed[*condition,s][metric]) for s in PAIRING]
                stats(row, values, (scope, condition), metric + "_")

    cross = indexed(rows("fault-cross-model"), lambda r: fault_key(dict(r, model="M2")))
    require(cross.keys() == {k for k in conditions if k[0] == "M2"}, "cross-model coverage")
    for key, row in cross.items():
        require(int(row["n_common_seeds"]) == 5, key)
        drops = [float(summary["matched",m,*key[1:]]["macro_f1_drop_pp_mean"]) for m in MODELS]
        close(row["M2_drop_pp"], drops[0], key)
        close(row["M4_drop_pp"], drops[1], key)
        close(row["difference_M2_minus_M4_pp"], drops[0] - drops[1], key)
    return len(trials), totals


def main():
    expected = set(product(MODELS, PROFILES, PAIRING))
    verify_qat(expected)
    verify_d2(expected)
    trials, totals = verify_faults()
    coverage = json.loads((RELEASE / "coverage.json").read_text())
    require(coverage == dict(qat=len(expected), d2_pass=len(expected), trials=trials,
                             checked_errors=totals.pop("checked_error"), **totals), coverage)
    print("Verified 160 QAT rows, 160 D2 rows, 7,200 fault trials and 691,200 predictions.")


if __name__ == "__main__":
    main()
