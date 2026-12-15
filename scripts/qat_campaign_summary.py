"""Aggregate verified production QAT seed records and compare them with Week 1 FP32."""

import argparse
import json
from pathlib import Path

from _bootstrap import ROOT
from local_campaign import verify_backup
from tinyfault.datasets.common import file_hash
from tinyfault.evaluation.aggregate import aggregate_records
from tinyfault.tflm.selection import median_validation_row
from tinyfault.tracking.parquet import ParquetTracker, arrow_modules
from tinyfault.utils.io import atomic_write, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def completed_rows(root, campaign):
    model, profile = campaign.parts
    width = {"Q1": 8, "Q2": 4}[profile]
    rows = []
    for seed in range(5):
        name = campaign / f"seed-{seed}"
        source = root / "production" / name
        backup_root = root / "backups" / name
        if not backup_root.is_dir():
            continue
        backup = verify_backup(backup_root)
        for file, expected in backup["files"].items():
            if file_hash(source / file) != expected["sha256"]:
                raise ValueError(f"Live run differs from the verified seed backup: {name}/{file}")
        row, = ParquetTracker(source / "results/experiments.parquet").read()
        metadata = json.loads(row["metadata_json"])
        agreement = read_json(source / "d2-agreement.json")
        best_sha = metadata["best_checkpoint_sha256"]
        if (row["status"] != "complete" or row["is_synthetic"] or row["seed"] != seed
                or row["model_id"] != model or row["run_id"] != backup["run_id"] or backup["seed"] != seed
                or metadata["config"]["qat"]["weight_bits"] != width
                or metadata["config"]["qat"]["activation_bits"] != 8
                or metadata["identity"]["evaluation_backend"] != "d2_integer"
                or agreement["provenance"]["qat_checkpoint_sha256"] != best_sha
                or agreement["integer_metric"] != row["validation_metric"]):
            raise ValueError(f"Invalid QAT seed provenance: {name}")
        rows.append(row)
    return rows


def publish(root, output):
    reference = {row["model_id"]: row for row in read_json(ROOT / "results/week1/summary.json")}
    all_rows, summaries, pending, medians = [], [], [], []
    for model, fp32 in sorted(reference.items()):
        for profile in ("Q1", "Q2"):
            campaign = Path(model, profile)
            rows = completed_rows(root, campaign)
            all_rows.extend(rows)
            if len(rows) < 5:
                pending.append({"model_id": model, "profile": profile, "completed_seeds": sorted(r["seed"] for r in rows)})
                continue
            aggregate, = aggregate_records(rows)
            for key in ("model_id", "metric_name", "split_sha256", "preprocess_sha256", "dataset_version"):
                if aggregate[key] != fp32[key]:
                    raise ValueError(f"QAT and FP32 reference differ in {key}: {model}")
            result = {**aggregate, "profile": profile}
            result["d2_unresolved_seeds"] = [
                row["seed"] for row in rows
                if not read_json(root / "production" / campaign / f"seed-{row['seed']}" / "d2-agreement.json")["meets_d2"]
            ]
            for split in ("validation", "test"):
                name = f"{split}_mean"
                result[f"fp32_{name}"] = fp32[name]
                result[f"{split}_delta_vs_fp32"] = aggregate[name] - fp32[name]
            delta = result["validation_delta_vs_fp32"]
            if profile == "Q1":
                result["meets_q1_validation_quality"] = delta >= -0.01
                median = median_validation_row(rows)
                medians.append({"model_id": model, "seed": median["seed"], "run_id": median["run_id"],
                                "validation_metric": median["validation_metric"], "best_epoch": median["best_epoch"],
                                "checkpoint_sha256": json.loads(median["metadata_json"])["best_checkpoint_sha256"]})
            else:
                result["q2_validation_drop_review"] = delta < -0.05
            summaries.append(result)
    if len({row["run_id"] for row in all_rows}) != len(all_rows):
        raise ValueError("Multiple QAT records claim the same run ID")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "per-seed.json", all_rows)
    write_json(output / "summary.json", summaries)
    write_json(output / "pending.json", pending)
    write_json(output / "median-q1.json", medians)
    pa, pq = arrow_modules()
    for name, rows in (("experiments", all_rows), ("summary", summaries)):
        if rows:
            # Arrow derives fields from the first row. Include every optional field.
            fields = sorted({field for row in rows for field in row})
            table = pa.Table.from_pylist([{field: row.get(field) for field in fields} for row in rows])
            atomic_write(output / f"{name}.parquet", lambda temp: pq.write_table(table, temp, compression="zstd"))
    table = ["| Model | Profile | Validation mean ± sample SD | Test mean ± sample SD | Validation delta vs FP32 | Test delta vs FP32 |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in summaries:
        table.append(f"| {row['model_id']} | {row['profile']} | {row['validation_mean']:.6f} ± "
                     f"{row['validation_sample_std']:.6f} | {row['test_mean']:.6f} ± {row['test_sample_std']:.6f} | "
                     f"{row['validation_delta_vs_fp32']:+.6f} | {row['test_delta_vs_fp32']:+.6f} |")
    (output / "comparison.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    (output / "SHA256SUMS.txt").write_text("".join(
        f"{file_hash(path)}  {path.name}\n" for path in sorted(output.iterdir())), encoding="utf-8")
    print(json.dumps({"verified_runs": len(all_rows), "complete_cohorts": len(summaries), "expected_runs": 50}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    publish(args.root.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
