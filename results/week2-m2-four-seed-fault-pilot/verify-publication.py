"""Reconcile the public M2 pilot and M2/M4 technical summary tables."""
import csv
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

PILOT = Path(__file__).resolve().parent
CLOSURE = PILOT.with_name("week2-m2-m4-technical-closure")
SEEDS = (42, 256, 512, 1024)
WIDTHS = (4, 8, 12, 16)
RATES = ("0.00001", "0.0001", "0.001")
METRICS = ("clean_accuracy", "faulty_accuracy", "accuracy_drop_pp",
           "clean_macro_f1", "faulty_macro_f1", "macro_f1_drop_pp")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def close(expected, value):
    require(math.isclose(expected, float(value), rel_tol=0, abs_tol=1e-10),
            f"Expected {expected}, got {value}")


def main():
    trials = read(PILOT / "per-trial-results.csv")
    require(Counter(int(row["seed"]) for row in trials) == dict.fromkeys(SEEDS, 720), "M2 trial counts")
    conditions = {(f"{profile}{width}", role, ber)
                  for profile, width, ber in itertools.product(("W", "A", "B", "Joint"), WIDTHS, RATES)
                  for role in ("WAB" if profile == "Joint" else (profile,))}
    cohorts = {}
    groups = defaultdict(list)
    for row in trials:
        profile, role, ber = key = tuple(row[name] for name in ("profile", "role", "ber"))
        seed, trial = int(row["seed"]), int(row["trial"])
        require(row["model"] == "M2" and key in conditions and 0 <= trial < 10, key)
        require(int(row["planned"]) == int(row["available"]) == 96
                and int(row["unavailable"]) == int(row["checked_error"]) == 0, key)
        mode = "FM2" if role == "A" else "FM3"
        payload = json.dumps([seed, trial, mode, ber], separators=(",", ":")).encode()
        digest = hashlib.sha256(b"tinyfault:fault:trial:v1\x00" + payload).hexdigest()
        require(row["trial_digest"] == digest and row["mode"] == mode, key)
        groups[seed, *key].append(row)
        for metric in ("accuracy", "macro_f1"):
            close(100 * (float(row[f"clean_{metric}"]) - float(row[f"faulty_{metric}"])),
                  row[f"{metric}_drop_pp"])
    require(set(groups) == {(seed, *condition) for seed in SEEDS for condition in conditions}, "Full matrix")
    seed_rows = read(PILOT / "per-seed-results.csv")
    for row in seed_rows:
        key = tuple(row[name] for name in ("profile", "role", "ber"))
        cohort_key = row["model"], int(row["seed"]), *key
        require(cohort_key not in cohorts, cohort_key)
        require(int(row["trials"]) == 10 and int(row["planned"]) == 960, cohort_key)
        cohorts[cohort_key] = row
        if row["model"] == "M2":
            series = groups[int(row["seed"]), *key]
            require(sorted(int(item["trial"]) for item in series) == list(range(10)), key)
            for metric in METRICS:
                values = [float(item[metric]) for item in series]
                close(mean(values), row[metric])
                close(stdev(values), row[f"{metric}_trial_sd"])
    aggregate = read(PILOT / "aggregate-results.csv")
    require(len(aggregate) == 288, "Aggregate row count")
    for row in aggregate:
        expected_seeds = (*SEEDS, 2027) if (row["scope"], row["model"]) == ("full", "M4") else SEEDS
        require(tuple(map(int, row["seeds"].split())) == expected_seeds and int(row["n"]) == len(expected_seeds), row)
        key = tuple(row[name] for name in ("profile", "role", "ber"))
        for metric in METRICS:
            values = [float(cohorts[row["model"], seed, *key][metric]) for seed in expected_seeds]
            close(mean(values), row[f"{metric}_mean"])
            close(stdev(values), row[f"{metric}_sample_sd"])
    summary = json.loads((PILOT / "cohort-summary.json").read_text())
    new = [row for row in trials if int(row["seed"]) != 42]
    require(len(new) == summary["coverage"]["new_planned_sample_trials"] // 96 == 2160, "Extension counts")
    require(sum(int(row["planned"]) for row in new) == 207360, "New sample-trials")
    require(len({(row["seed"], row["profile"]) for row in new}) ==
            summary["clean_reference"]["checkpoints"] == 48, "Checkpoint coverage")
    d2_results = read(CLOSURE / "reference-validation.csv")
    for model, n, matches, exact in (("M2", 64, 284477, 6), ("M4", 80, 116240, 12)):
        rows = [row for row in d2_results if row["model"] == model]
        require(len(rows) == n and sum(int(row["decisions_equal"]) for row in rows) == matches
                and sum(row["exact_logit_tensor"] == "True" for row in rows) == exact, model)
        metric = "accuracy_gap_pp" if model == "M2" else "macro_f1_gap_pp"
        require(all(int(row["decisions_equal"]) / int(row["n"]) >= .999
                    and abs(float(row[metric])) <= .1 for row in rows), model)
    print("Reconciled 2,880 M2 trials, 288 aggregate rows and 144 D2 checkpoints.")


if __name__ == "__main__":
    main()
