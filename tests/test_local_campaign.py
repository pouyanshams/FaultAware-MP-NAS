import contextlib
import io
from pathlib import Path
import signal
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

from common import ROOT, config
from tinyfault.datasets.common import DatasetBundle
from tinyfault.tracking.parquet import ParquetTracker
from tinyfault.training.checkpoint import load_checkpoint
from tinyfault.training.engine import TrainingSession
from tinyfault.utils.provenance import code_info, environment_info

sys.path.insert(0, str(ROOT / "scripts"))
from benchmark_m2 import require_validation
from local_campaign import Campaign, read_json, verify_backup


class LocalCampaignTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(folder) / "fixture-campaign"
        self.cfg = config("m4_har_cnn.yaml")
        self.cfg["training"].update(epochs=1, batch_size=2)
        self.enterContext(patch("tinyfault.training.engine.validate_config", side_effect=lambda value: value))
        self.enterContext(patch("tinyfault.config.validate_config", side_effect=lambda value: value))
        generator = torch.Generator().manual_seed(7)
        data = TensorDataset(torch.randn(4, 9, 128, generator=generator), torch.arange(4))
        self.bundle = DatasetBundle(
            {split: data for split in ("train", "validation", "test")},
            {"dataset": "uci_har", "split_sha256": "fixture-split", "preprocess_sha256": "fixture-preprocess",
             "splits": {split: [f"{split}-{i}" for i in range(4)] for split in ("train", "validation", "test")}},
        )
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def campaign(self):
        return Campaign(self.root, self.cfg, self.bundle, "cpu", code_info(ROOT), environment_info("cpu"))

    def test_pause_resume_all_seeds_export_aggregate_and_skip(self):
        campaign = self.campaign()
        report = campaign.progress

        def pause(event):
            report(event)
            if event["event"] == "step":
                signal.raise_signal(signal.SIGTERM)

        campaign.progress = pause
        campaign.run()
        seed = self.root / "seeds/seed-0"
        last, = (seed / "checkpoints").glob("*/last.pt")
        self.assertEqual(load_checkpoint(last)["state"]["global_step"], 1)
        self.assertEqual(load_checkpoint(last)["state"]["status"], "paused")
        self.assertFalse((last.parent / "test_evaluation.json").exists())
        self.assertFalse((self.root / "seeds/seed-1").exists())
        self.assertFalse((self.root / "backups/seed-0").exists())

        self.campaign().run()
        records = ParquetTracker(self.root / "results/experiments.parquet").read()
        self.assertEqual(sorted(row["seed"] for row in records), list(range(5)))
        self.assertEqual(load_checkpoint(last)["state"]["global_step"], 2)
        self.assertEqual(read_json(last.parent / "test_evaluation.json")["status"], "complete")
        self.assertEqual(read_json(self.root / "results/summary.json")[0]["n"], 5)
        self.assertTrue((self.root / "results/summary.parquet").is_file())
        for index in range(5):
            receipt = verify_backup(self.root / "backups" / f"seed-{index}")
            self.assertEqual(receipt["seed"], index)
            self.assertTrue(any(name.endswith("/best.pt") for name in receipt["files"]))
        before = last.stat().st_mtime_ns
        aggregate = self.root / "results/summary.parquet"
        aggregate_time = aggregate.stat().st_mtime_ns
        with patch.object(TrainingSession, "run", side_effect=AssertionError("Completed seed was restarted")):
            self.campaign().run()
        self.assertEqual(last.stat().st_mtime_ns, before)
        self.assertEqual(aggregate.stat().st_mtime_ns, aggregate_time)

        event_log, = (seed / "logs").glob("*/events.jsonl")
        with event_log.open("a") as stream:
            stream.write("changed live artifact\n")
        with self.assertRaisesRegex(ValueError, "differs from its verified backup"):
            self.campaign().run()
        self.assertEqual(last.stat().st_mtime_ns, before)

    def test_recovers_completed_checkpoint_before_record_publish(self):
        campaign = self.campaign()
        campaign.prepare()
        seed_root = self.root / "seeds/seed-0"
        tracker = ParquetTracker(seed_root / "results/experiments.parquet")
        session, _ = campaign.train_seed(0, seed_root, tracker, None)
        tracker.path.unlink()  # Emulate interruption before the final Parquet row was committed.
        ledger = session.run_dir / "test_evaluation.json"
        old = ledger.read_bytes()
        with patch.object(TrainingSession, "_evaluate", side_effect=AssertionError("Test was repeated")):
            self.assertEqual(campaign.run_seed(0, None)["status"], "complete")
        self.assertEqual(ledger.read_bytes(), old)
        self.assertTrue(verify_backup(self.root / "backups/seed-0"))

    def test_refuses_missing_checkpoint_and_corrupt_archive(self):
        campaign = self.campaign()
        campaign.prepare()
        campaign.run_seed(0, None)
        backup = self.root / "backups/seed-0"
        with (backup / "seed.tar.gz").open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "archive checksum differs"):
            verify_backup(backup)
        last, = (self.root / "seeds/seed-0/checkpoints").glob("*/last.pt")
        last.unlink()
        with self.assertRaisesRegex(ValueError, "Missing latest checkpoint"):
            self.campaign().run()
        self.assertFalse((self.root / "seeds/seed-1").exists())

    def test_campaign_manifest_mismatch_stops_before_training(self):
        campaign = self.campaign()
        campaign.prepare()
        (self.root / "manifests/uci_har/train.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "train split IDs differ"):
            self.campaign().run()
        self.assertFalse((self.root / "seeds").exists())

    def test_m2_benchmark_requires_matching_official_validation(self):
        report = {"speech_commands_v2": "PASS", "datasets": {"speech_commands": {
            "status": "PASS", "split_sha256": self.bundle.split_sha256,
            "preprocess_sha256": self.bundle.preprocess_sha256,
        }}}
        require_validation(report, self.bundle)
        report["datasets"]["speech_commands"]["split_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "matching M2 fingerprints"):
            require_validation(report, self.bundle)
