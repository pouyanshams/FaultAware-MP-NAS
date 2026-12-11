"""Reproduce the Week 1 results from the five production Parquet files."""

import argparse
import json
from pathlib import Path

from _bootstrap import ROOT
from tinyfault.config import load_config, scientific_hash, verify_sources
from tinyfault.evaluation.aggregate import GROUP_FIELDS, aggregate_records
from tinyfault.tracking.parquet import ParquetTracker, arrow_modules
from tinyfault.utils.io import atomic_write


CAMPAIGNS = (
    ("m1_resnet8", "CIFAR-10", "results/M1-CIFAR10/experiments.parquet"),
    ("m2_dscnn", "Speech Commands V2", "results/week1/m2/experiments.parquet"),
    ("m3_autoencoder", "ToyCar", "results/production/m3-toycar-cpu/results/experiments.parquet"),
    ("m4_har_cnn", "UCI HAR", "results/production/m4-uci-har-mps/results/experiments.parquet"),
    ("m5_mitbih_cnn", "MIT-BIH", "results/production/m5-mitbih-mps/results/experiments.parquet"),
)

STATISTICS = (
    "n", "ddof", "validation_mean", "validation_sample_variance", "validation_sample_std",
    "test_mean", "test_sample_variance", "test_sample_std",
)

SEED_FIELDS = ("model_id", "seed", "run_id", "best_epoch", "validation_metric", "test_metric", "train_seconds")


def results():
    verify_sources(ROOT)
    summary = []
    seeds = []
    for config_name, dataset, path in CAMPAIGNS:
        config = load_config(ROOT / "configs" / f"{config_name}.yaml")
        rows = ParquetTracker(ROOT / path).read()
        model = config["model"]["id"]
        if len(rows) != 5 or any(row["model_id"] != model for row in rows):
            raise ValueError(f"Expected five production rows for {model} in {path}")
        cohort = aggregate_records(rows)
        if len(cohort) != 1 or cohort[0]["seed_protocol"] != "five":
            raise ValueError(f"Expected one compatible five-seed cohort in {path}")
        aggregate = cohort[0]
        if aggregate["config_sha256"] != scientific_hash(config):
            raise ValueError(f"Scientific configuration mismatch in {path}")
        summary.append({
            **{key: aggregate[key] for key in (*GROUP_FIELDS, *STATISTICS)},
            "dataset": dataset,
            "input_parquet": path,
        })
        seeds.extend({key: row[key] for key in SEED_FIELDS} for row in sorted(rows, key=lambda row: row["seed"]))
    return summary, seeds


def markdown(summary):
    lines = [
        "| Model | Dataset | Metric | Seeds | Validation mean ± sample SD | Test mean ± sample SD |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    metrics = {"accuracy": "Accuracy", "mean_machine_id_roc_auc": "Mean machine ROC-AUC", "macro_f1": "Macro-F1"}
    for row in summary:
        metric = metrics.get(row["metric_name"], row["metric_name"])
        lines.append(
            f"| {row['model_id']} | {row['dataset']} | {metric} | {row['n']} | "
            f"{row['validation_mean']:.6f} ± {row['validation_sample_std']:.6f} | "
            f"{row['test_mean']:.6f} ± {row['test_sample_std']:.6f} |"
        )
    return "\n".join(lines) + "\n"


def seed_markdown(seeds):
    lines = [
        "| Model | Seed | Selected epoch | Validation | Test | Training time (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in seeds:
        lines.append(
            f"| {row['model_id']} | {row['seed']} | {row['best_epoch']} | "
            f"{row['validation_metric']:.6f} | {row['test_metric']:.6f} | {row['train_seconds']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("markdown", "json", "parquet"), default="markdown")
    parser.add_argument("--table", choices=("summary", "seeds"), default="summary")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary, seeds = results()
    rows = summary if args.table == "summary" else seeds
    if args.format == "parquet":
        if args.output is None:
            parser.error("--output is required for Parquet")
        pa, pq = arrow_modules()
        atomic_write(args.output, lambda path: pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd"))
        return
    if args.format == "markdown":
        content = markdown(summary) if args.table == "summary" else seed_markdown(seeds)
    else:
        content = json.dumps(rows, indent=2) + "\n"
    if args.output is None:
        print(content, end="")
    else:
        atomic_write(args.output, lambda path: path.write_text(content, encoding="utf-8"))


if __name__ == "__main__":
    main()
