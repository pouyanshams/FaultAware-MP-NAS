import argparse
import json

from _bootstrap import ROOT as ROOT  # Import also initializes the source path.
from tinyfault.evaluation.aggregate import aggregate_records
from tinyfault.tracking.parquet import ParquetTracker, arrow_modules
from tinyfault.utils.io import atomic_write


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate complete real cohorts with ddof=1"
    )
    parser.add_argument("--input", default="results/experiments.parquet")
    parser.add_argument("--output", default="results/summary.parquet")
    args = parser.parse_args()
    rows = aggregate_records(ParquetTracker(args.input).read())
    if not rows:
        parser.exit(
            2,
            "No complete real cohorts; no fabricated or synthetic summary was written.\n",
        )
    pa, pq = arrow_modules()
    table = pa.Table.from_pylist(rows)
    atomic_write(
        args.output, lambda temp: pq.write_table(table, temp, compression="zstd")
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
