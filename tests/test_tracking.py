import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

from common import record
from tinyfault.evaluation.aggregate import aggregate_records
from tinyfault.evaluation.once import evaluate_test_once
from tinyfault.tracking.events import EventLogger
from tinyfault.tracking.parquet import ParquetTracker, validate_record
from tinyfault.utils.io import atomic_write

HAS_ARROW = importlib.util.find_spec("pyarrow") is not None


class TrackingTests(unittest.TestCase):
    def test_sample_variance_and_std_ddof_one(self):
        rows = [record(i) for i in range(5)]
        result = aggregate_records(rows)[0]
        self.assertAlmostEqual(result["validation_mean"], 0.7)
        self.assertAlmostEqual(result["validation_sample_variance"], 0.025)
        self.assertAlmostEqual(result["validation_sample_std"], math.sqrt(0.025))
        self.assertEqual(result["ddof"], 1)

    def test_three_seed_protocol_and_no_mixing(self):
        results = aggregate_records(
            [record(i) for i in range(5)] + [record(i, "three") for i in range(3)]
        )
        self.assertEqual(sorted(r["n"] for r in results), [3, 5])

    def test_missing_and_duplicate_seeds_rejected(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            aggregate_records([record(i) for i in range(4)])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            aggregate_records([record(i) for i in range(5)] + [record(0)])

    def test_synthetic_and_failed_runs_never_aggregate(self):
        rows = [record(i, synthetic=True) for i in range(5)]
        failed = record()
        failed["status"] = "failed"
        self.assertEqual(aggregate_records(rows + [failed]), [])

    def test_changed_preprocess_hash_cannot_be_pooled(self):
        rows = [record(i) for i in range(5)]
        rows[-1]["preprocess_sha256"] = "different"
        with self.assertRaises(ValueError):
            aggregate_records(rows)

    def test_nonfinite_and_out_of_range_metrics_rejected(self):
        for x in (float("nan"), float("inf"), -0.1, 1.1):
            row = record()
            row["test_metric"] = x
            with self.assertRaises(ValueError):
                validate_record(row)

    def test_completed_run_requires_both_metrics(self):
        row = record()
        row["test_metric"] = None
        with self.assertRaises(ValueError):
            validate_record(row)

    def test_atomic_write_failure_keeps_previous_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "state"
            p.write_text("old")

            def broken(temp):
                temp.write_text("new")
                raise RuntimeError("crash")

            with self.assertRaises(RuntimeError):
                atomic_write(p, broken)
            self.assertEqual(p.read_text(), "old")
            self.assertEqual(len(list(Path(d).iterdir())), 1)

    def test_json_event_log_contains_actual_event(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "events.jsonl"
            logger = EventLogger(p, "test")
            logger.emit("example", is_synthetic=True)
            logger.close()
            event = json.loads(p.read_text())
            self.assertEqual(event["event"], "example")
            self.assertTrue(event["is_synthetic"])

    def test_test_metric_is_evaluated_once(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.json"
            calls = []

            def callback():
                calls.append(1)
                return 0.5

            self.assertEqual(evaluate_test_once(path, {"epoch": 1}, callback), 0.5)
            self.assertEqual(evaluate_test_once(path, {"epoch": 1}, callback), 0.5)
            self.assertEqual(len(calls), 1)
            with self.assertRaises(ValueError):
                evaluate_test_once(path, {"epoch": 2}, callback)

    def test_interrupted_test_is_not_silently_repeated(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.json"

            def callback():
                raise RuntimeError("interrupted")

            with self.assertRaises(RuntimeError):
                evaluate_test_once(path, {"id": 1}, callback)
            with self.assertRaisesRegex(RuntimeError, "Reconcile"):
                evaluate_test_once(path, {"id": 1}, lambda: 0.5)


@unittest.skipUnless(
    HAS_ARROW,
    "PyArrow unavailable: real Parquet integration requires requirements/core.txt",
)
class ParquetIntegrationTests(unittest.TestCase):
    def test_actual_parquet_backed_session_pause_and_resume(self):
        from common import ROOT, config, synthetic_components
        from tinyfault.training.engine import TrainingSession

        with tempfile.TemporaryDirectory() as d:
            session = TrainingSession(
                config(),
                synthetic_components(0),
                repo_root=ROOT,
                output_root=d,
                seed=0,
                device="cpu",
                is_synthetic=True,
            )
            session.run(stop_after_steps=1, install_signal_handlers=False)
            resumed = TrainingSession(
                config(),
                synthetic_components(0),
                repo_root=ROOT,
                output_root=d,
                seed=0,
                device="cpu",
                is_synthetic=True,
                resume=session.last_path,
            )
            resumed.run(install_signal_handlers=False)
            rows = ParquetTracker(Path(d) / "results/experiments.parquet").read()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "complete")
            self.assertTrue(rows[0]["is_synthetic"])
            self.assertEqual(aggregate_records(rows), [])

    def test_actual_parquet_round_trip_and_idempotent_upsert(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "experiments.parquet"
            tracker = ParquetTracker(path)
            row = record()
            tracker.upsert(row)
            tracker.upsert(row)
            self.assertEqual(tracker.read(), [row])
            self.assertEqual(path.read_bytes()[:4], b"PAR1")
            with self.assertRaises(ValueError):
                tracker.upsert({**row, "test_metric": 0.9})

    def test_actual_five_seed_parquet_aggregation(self):
        with tempfile.TemporaryDirectory() as d:
            tracker = ParquetTracker(Path(d) / "experiments.parquet")
            for i in range(5):
                tracker.upsert(record(i))
            self.assertAlmostEqual(
                aggregate_records(tracker.read())[0]["validation_sample_variance"],
                0.025,
            )


if __name__ == "__main__":
    unittest.main()
