import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from common import ROOT, config
from tinyfault.config import (
    ConfigurationError,
    read_yaml,
    selected_seeds,
    validate_config,
    verify_sources,
)


class ConfigTests(unittest.TestCase):
    def test_build_metadata_does_not_change_source_fingerprint(self):
        from tinyfault.utils.provenance import code_info

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "src/tinyfault/example.py"
            source.parent.mkdir(parents=True)
            source.write_text("value = 1\n")
            before = code_info(root)["source_sha256"]
            metadata = root / "src/tinyfault.egg-info/PKG-INFO"
            metadata.parent.mkdir(parents=True)
            metadata.write_text("Generated build metadata")
            self.assertEqual(before, code_info(root)["source_sha256"])
            source.write_text("value = 2\n")
            self.assertNotEqual(before, code_info(root)["source_sha256"])

    def test_all_five_configs_match_locked_shapes_counts_recipes(self):
        expected = [
            ("m1_resnet8.yaml", "M1", [3, 32, 32], 77706, 12501632, 200, 128),
            ("m2_dscnn.yaml", "M2", [1, 49, 10], 22604, 2656768, 36, 100),
            ("m3_autoencoder.yaml", "M3", [640], 265864, 264192, 100, 512),
            ("m4_har_cnn.yaml", "M4", [9, 128], 37862, 2806144, 100, 64),
            ("m5_mitbih_cnn.yaml", "M5", [1, 256], 27621, 1407136, 60, 256),
        ]
        for name, mid, shape, params, macs, epochs, batch in expected:
            with self.subTest(model=mid):
                c = config(name)
                self.assertEqual(
                    (
                        c["model"]["id"],
                        c["dataset"]["input_shape"],
                        c["model"]["expected_folded_params"],
                        c["model"]["expected_macs"],
                        c["training"]["epochs"],
                        c["training"]["batch_size"],
                    ),
                    (mid, shape, params, macs, epochs, batch),
                )

    def test_source_documents_unchanged(self):
        verify_sources(ROOT)

    def test_contract_rejects_silent_architecture_change(self):
        c = config()
        c["model"]["stem"]["out_channels"] = 26
        with self.assertRaises(ConfigurationError):
            validate_config(c)

    def test_contract_rejects_silent_frontend_change(self):
        c = config("m2_dscnn.yaml")
        c["dataset"]["preprocessing"]["mfcc"]["center"] = True
        with self.assertRaises(ConfigurationError):
            validate_config(c)

    def test_contract_rejects_silent_training_recipe_change(self):
        c = config()
        c["training"]["epochs"] = 2
        with self.assertRaises(ConfigurationError):
            validate_config(c)

    def test_fp32_policy_cannot_be_relaxed(self):
        for key in ("amp", "autocast", "tf32"):
            c = config()
            c["precision"][key] = True
            with self.assertRaises(ConfigurationError):
                validate_config(c)

    def test_exact_resume_rejects_prefetch_workers(self):
        c = config()
        c["runtime"]["num_workers"] = 2
        with self.assertRaises(ConfigurationError):
            validate_config(c)

    def test_five_and_three_seed_protocols(self):
        self.assertEqual(selected_seeds(), (0, 1, 2, 3, 4))
        self.assertEqual(selected_seeds("three"), (0, 1, 2))
        with self.assertRaises(ConfigurationError):
            selected_seeds("three", 4)
        with self.assertRaises(ConfigurationError):
            selected_seeds("five", True)

    def test_duplicate_keys_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.yaml"
            p.write_text("x: 1\nx: 2\n")
            with self.assertRaises(ConfigurationError):
                read_yaml(p)

    def test_inheritance_cycle_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.yaml"
            p.write_text("extends: bad.yaml\n")
            with self.assertRaises(ConfigurationError):
                read_yaml(p)

    def test_production_cli_fails_at_deferred_loader_without_creating_results(self):
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "train.py"),
                    "--config",
                    str(ROOT / "configs/m1_resnet8.yaml"),
                    "--seed",
                    "0",
                    "--device",
                    "cpu",
                    "--output-root",
                    d,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertIn("deferred to Phase 2", p.stderr)
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_cli_dry_run_all_seeds_and_reduced_protocol(self):
        for args, expected in [
            ([], [0, 1, 2, 3, 4]),
            (["--seed-protocol", "three"], [0, 1, 2]),
        ]:
            p = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "train.py"),
                    "--config",
                    str(ROOT / "configs/m1_resnet8.yaml"),
                    "--dry-run",
                    *args,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            import json

            self.assertEqual(json.loads(p.stdout)["seeds"], expected)

    def test_mitbih_leakage_record_is_excluded_and_test_preserved(self):
        c = config("m5_mitbih_cnn.yaml")["dataset"]["split"]
        self.assertNotIn(201, c["development_records"])
        self.assertIn(202, c["test_records"])
        self.assertEqual(
            (len(c["development_records"]), len(c["test_records"])), (21, 22)
        )


if __name__ == "__main__":
    unittest.main()
