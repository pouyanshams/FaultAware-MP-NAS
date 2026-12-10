import os
import random
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from common import (
    ROOT,
    MemoryTracker,
    assert_nested_equal,
    config,
    synthetic_components,
)
import numpy as np
import torch
from torch.utils.data import Dataset
from tinyfault.training.checkpoint import CheckpointTimer, load_checkpoint
from tinyfault.training.engine import TrainingSession


class StochasticDataset(Dataset):
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        x, y = self.base[index]
        return x + 0.001 * (
            random.random() + float(np.random.rand()) + torch.rand_like(x)
        ), y


def components(seed=0):
    value = synthetic_components(seed)
    value.train_dataset = StochasticDataset(value.train_dataset)
    return value


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def session(self, directory, seed=0, resume=None, clock=time.monotonic):
        return TrainingSession(
            config(),
            components(seed),
            repo_root=ROOT,
            output_root=directory,
            seed=seed,
            device="cpu",
            resume=resume,
            tracker=MemoryTracker(),
            is_synthetic=True,
            clock=clock,
        )

    def test_interrupted_mid_epoch_matches_uninterrupted_weights_optimizer_scheduler(
        self,
    ):
        with tempfile.TemporaryDirectory() as d:
            full = self.session(Path(d) / "full")
            full.run(install_signal_handlers=False)
            baseline = load_checkpoint(full.last_path)
            partial = self.session(Path(d) / "resumed")
            paused = partial.run(stop_after_steps=1, install_signal_handlers=False)
            self.assertEqual(paused["status"], "paused")
            checkpoint = load_checkpoint(partial.last_path)
            self.assertEqual(checkpoint["sampler"]["cursor"], 1)
            self.assertEqual(checkpoint["state"]["epoch"], 0)
            resumed = self.session(Path(d) / "resumed", resume=partial.last_path)
            result = resumed.run(install_signal_handlers=False)
            final = load_checkpoint(resumed.last_path)
            self.assertEqual(result["status"], "complete")
            for key in ("model", "optimizer", "scheduler", "sampler", "rng", "loader_rng"):
                assert_nested_equal(self, baseline[key], final[key])
            self.assertEqual(
                baseline["state"]["global_step"], final["state"]["global_step"]
            )
            self.assertEqual(
                baseline["state"]["best_metric"], final["state"]["best_metric"]
            )
            self.assertEqual(
                baseline["state"]["test_metric"], final["state"]["test_metric"]
            )

    def test_checkpoint_contains_config_git_hash_rng_and_position(self):
        with tempfile.TemporaryDirectory() as d:
            session = self.session(d)
            session.run(stop_after_steps=1, install_signal_handlers=False)
            ckpt = load_checkpoint(session.last_path)
            for key in (
                "model",
                "optimizer",
                "scheduler",
                "rng",
                "config",
                "git_sha",
                "state",
                "sampler",
                "identity",
                "loader_rng",
            ):
                self.assertIn(key, ckpt)
            self.assertEqual(
                ckpt["rng"].keys(), {"python", "numpy", "torch_cpu", "torch_cuda"}
            )

    def test_resume_rejects_seed_change(self):
        with tempfile.TemporaryDirectory() as d:
            session = self.session(d)
            session.run(stop_after_steps=1, install_signal_handlers=False)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                self.session(d, seed=1, resume=session.last_path)

    def test_best_checkpoint_not_accepted_as_resume_state(self):
        with tempfile.TemporaryDirectory() as d:
            session = self.session(d)
            session.run(install_signal_handlers=False)
            with self.assertRaisesRegex(ValueError, "last.pt"):
                self.session(d, resume=session.best_path)

    def test_completed_resume_does_not_evaluate_test_again(self):
        with tempfile.TemporaryDirectory() as d:
            session = self.session(d)
            session.run(install_signal_handlers=False)
            resumed = self.session(d, resume=session.last_path)

            def forbidden(*args):
                raise AssertionError("Test was repeated")

            resumed.components.evaluate = forbidden
            self.assertEqual(
                resumed.run(install_signal_handlers=False)["status"], "complete"
            )

    def test_ten_minute_timer_without_sleep(self):
        now = [0.0]
        timer = CheckpointTimer(600, lambda: now[0])
        now[0] = 599.9
        self.assertFalse(timer.due())
        now[0] = 600.0
        self.assertTrue(timer.due())
        timer.reset()
        now[0] = 1199.9
        self.assertFalse(timer.due())

    def test_periodic_checkpoint_triggered_in_engine_with_injected_clock(self):
        class Clock:
            def __init__(self):
                self.t = 0.0

            def __call__(self):
                self.t += 250.0
                return self.t

        with tempfile.TemporaryDirectory() as d:
            session = self.session(d, clock=Clock())
            session.run(install_signal_handlers=False)
            events = (Path(d) / "logs" / session.run_id / "events.jsonl").read_text()
            self.assertIn('"event": "periodic_checkpoint"', events)

    def test_invalid_checkpoint_schema_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "invalid.pt"
            torch.save({"checkpoint_version": 999}, p)
            with self.assertRaises(ValueError):
                load_checkpoint(p)

    def test_real_recipe_cannot_use_artificial_step_limit(self):
        with tempfile.TemporaryDirectory() as d:
            session = TrainingSession(
                config(),
                components(),
                repo_root=ROOT,
                output_root=d,
                seed=0,
                device="cpu",
                tracker=MemoryTracker(),
                is_synthetic=False,
            )
            with self.assertRaises(ValueError):
                session.run(stop_after_steps=1, install_signal_handlers=False)

    @unittest.skipUnless(os.name == "posix", "POSIX signal test")
    def test_actual_sigterm_saves_a_safe_paused_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            process = subprocess.Popen(
                [sys.executable, str(ROOT / "tests/fixtures/interrupt_worker.py"), d],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                deadline = time.monotonic() + 15
                seen = False
                while time.monotonic() < deadline and process.poll() is None:
                    paths = list((Path(d) / "logs").glob("*/events.jsonl"))
                    if paths and '"event": "step"' in paths[0].read_text():
                        seen = True
                        break
                    time.sleep(0.02)
                self.assertTrue(seen, "Worker did not reach a training step")
                process.send_signal(signal.SIGTERM)
                stdout, stderr = process.communicate(timeout=10)
                self.assertEqual(process.returncode, 0, stderr)
                path = next((Path(d) / "checkpoints").glob("*/last.pt"))
                checkpoint = load_checkpoint(path)
                self.assertEqual(checkpoint["state"]["status"], "paused")
                self.assertGreater(checkpoint["state"]["global_step"], 0)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()


if __name__ == "__main__":
    unittest.main()
