"""CPU-only D1 checks. All updates use synthetic data and temporary outputs."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from common import ROOT, MemoryTracker, assert_nested_equal, config
import torch
from torch import nn
from torch.utils.data import TensorDataset
from tinyfault.config import ConfigurationError, load_config, scientific_hash, validate_config
from tinyfault.models import build_model
from tinyfault.qat.config import resolve_qat_config
from tinyfault.qat.model import QATModel, fold_batch_norm
from tinyfault.qat.quantizers import (
    ActivationFakeQuantizer,
    WeightFakeQuantizer,
    quantize_bias,
    round_half_away,
    search_weight_clipping,
)
from tinyfault.qat.training import qat_components
from tinyfault.training.checkpoint import load_checkpoint, save_checkpoint
from tinyfault.training.engine import TrainingSession
from tinyfault.training.reference import evaluator
from tinyfault.utils.seeds import seed_everything


MODELS = (
    "m1_resnet8.yaml", "m2_dscnn.yaml", "m3_autoencoder.yaml",
    "m4_har_cnn.yaml", "m5_mitbih_cnn.yaml",
)


def recipe(weights=4, activations=8, name=MODELS[0]):
    return resolve_qat_config({
        **config(name), "qat": {"weight_bits": weights, "activation_bits": activations},
    })


class QATTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        seed_everything(0)

    def test_folding_equivalence_on_all_five_frozen_models(self):
        for name in MODELS:
            with self.subTest(model=name):
                cfg = config(name)
                original = build_model(cfg).eval()
                with torch.no_grad():
                    for layer in original.modules():
                        if isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d)):
                            layer.running_mean.uniform_(-0.3, 0.3)
                            layer.running_var.uniform_(0.7, 1.4)
                            layer.weight.uniform_(-0.8, 1.0)
                            layer.bias.uniform_(-0.2, 0.2)
                    features = torch.randn(3, *cfg["dataset"]["input_shape"])
                    expected = original(features)
                    folded = fold_batch_norm(original)
                    actual = folded(features)
                torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-5)
                self.assertTrue(any(isinstance(m, nn.BatchNorm1d | nn.BatchNorm2d) for m in original.modules()))
                self.assertFalse(any(isinstance(m, nn.BatchNorm1d | nn.BatchNorm2d) for m in folded.modules()))
                self.assertEqual(sum(p.numel() for p in folded.parameters()), cfg["model"]["expected_folded_params"])

    def test_mse_search_outlier_and_zero_channel_golden(self):
        weights = torch.tensor([[1.0, 0.4, 0.4, 0.4], [0.0, 0.0, 0.0, 0.0]])
        scales, indices = search_weight_clipping(weights, 2)
        torch.testing.assert_close(scales, torch.tensor([0.55, 1.0]), rtol=0, atol=0)
        self.assertEqual(indices.tolist(), [55, 100])
        code = WeightFakeQuantizer(2, 2)
        code.scale.copy_(scales)
        self.assertEqual(code.encode(weights).tolist(), [[1, 1, 1, 1], [0, 0, 0, 0]])
        with self.assertRaisesRegex(ValueError, "finite weights"):
            search_weight_clipping(torch.tensor([[float("nan")]]), 8)

    def test_all_weight_widths_per_output_channel_with_exact_ste(self):
        for width, maximum in ((2, 1), (4, 7), (8, 127)):
            with self.subTest(width=width):
                weight = torch.tensor(
                    [[[-1000.0, -0.5, 0.5, 1000.0]], [[-1000.0, -1.0, 1.0, 1000.0]]],
                    requires_grad=True,
                )
                quantizer = WeightFakeQuantizer(2, width)
                quantizer.scale.copy_(torch.tensor([1.0, 2.0]))
                expected = [[[-maximum, -1, 1, maximum]]] * 2
                self.assertEqual(quantizer.encode(weight).tolist(), expected)
                output = quantizer(weight)
                self.assertEqual(output[1, 0].tolist(), [-2 * maximum, -2, 2, 2 * maximum])
                gradient = torch.arange(1, 9).reshape_as(weight).float()
                output.backward(gradient)
                self.assertTrue(torch.equal(weight.grad, gradient))

    def test_clipping_scale_grid_for_all_weight_widths(self):
        weights = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0]])
        for width in (2, 4, 8):
            with self.subTest(width=width):
                scales, indices = search_weight_clipping(weights, width)
                qmax = (1 << (width - 1)) - 1
                self.assertEqual(indices.tolist(), [100, 100])
                self.assertTrue(torch.equal(scales, torch.tensor([1 / qmax, 2 / qmax])))

    def test_activation_golden_codes_and_exact_ste_for_all_widths(self):
        for width, lo, hi, zero, calibration in (
            (4, -8, 7, -8, [0.0, 15.0]),
            (8, -128, 127, 0, [-128.0, 127.0]),
            (16, -32767, 32767, 0, [-32767.0, 32767.0]),
        ):
            with self.subTest(width=width):
                quantizer = ActivationFakeQuantizer(width)
                quantizer(torch.tensor(calibration))
                self.assertEqual(quantizer.scale.item(), 1.0)
                self.assertEqual(quantizer.zero_point.item(), zero)
                self.assertEqual(quantizer.updates.item(), 1)
                quantizer.eval()
                values = torch.tensor([-1.0e10, -0.5, 0.0, 0.5, 1.0e10], requires_grad=True)
                expected = [lo, max(lo, zero - 1), zero, zero + 1, hi]
                self.assertEqual(quantizer.encode(values).tolist(), expected)
                output = quantizer(values)
                self.assertEqual(output.tolist(), [code - zero for code in expected])
                output.sum().backward()
                self.assertTrue(torch.equal(values.grad, torch.ones_like(values)))

    def test_observer_ema_frozen_mode_and_zero_range(self):
        quantizer = ActivationFakeQuantizer(8)
        self.assertTrue(torch.equal(quantizer(torch.zeros(3)), torch.zeros(3)))
        self.assertEqual((quantizer.scale.item(), quantizer.zero_point.item()), (1.0, 0))
        quantizer = ActivationFakeQuantizer(8)
        quantizer(torch.tensor([-2.0, 6.0]))
        quantizer(torch.tensor([-6.0, 2.0]))
        self.assertTrue(torch.equal(
            torch.stack([quantizer.minimum, quantizer.maximum]), torch.tensor([-2.04, 5.96])
        ))
        self.assertEqual(quantizer.updates.item(), 2)
        saved = {name: value.clone() for name, value in quantizer.state_dict().items()}
        quantizer.eval()(torch.tensor([-300.0, 500.0]))
        assert_nested_equal(self, saved, quantizer.state_dict())
        with self.assertRaisesRegex(ValueError, "initialized"):
            ActivationFakeQuantizer(4).eval()(torch.ones(3))
        with self.assertRaisesRegex(ValueError, "finite extrema"):
            quantizer.train()(torch.tensor([0.0, float("inf")]))
        assert_nested_equal(self, saved, quantizer.state_dict())

    def test_rounding_at_boundaries_and_bias_overflow(self):
        half = torch.tensor(0.5, dtype=torch.float64)
        below = torch.nextafter(half, torch.tensor(0.0, dtype=torch.float64))
        self.assertEqual(round_half_away(torch.stack([-half, -below, below, half])).tolist(), [-1, 0, 0, 1])
        bias = torch.tensor([-0.375, 0.75, -0.625])
        weight_scale = torch.tensor([0.5, 1.0, 0.5])
        self.assertEqual(quantize_bias(bias, torch.tensor(0.5), weight_scale).tolist(), [-2, 2, -3])
        self.assertEqual(quantize_bias(bias, torch.tensor(0.25), weight_scale).tolist(), [-3, 3, -5])
        self.assertEqual(quantize_bias(torch.tensor([-2147483648.0]), torch.tensor(1.0), torch.ones(1)).item(), -2147483648)
        with self.assertRaisesRegex(ValueError, "signed int32"):
            quantize_bias(torch.tensor([2147483648.0]), torch.tensor(1.0), torch.ones(1))

    def test_qat_model_all_five_graphs_and_every_width_pair(self):
        pairs = [(w, a) for w in (2, 4, 8) for a in (4, 8, 16)]
        for name, widths in zip(MODELS, pairs, strict=False):
            with self.subTest(model=name, widths=widths):
                cfg = config(name)
                model = QATModel(build_model(cfg), *widths)
                feature = torch.randn(2, *cfg["dataset"]["input_shape"])
                output = model(feature)
                self.assertEqual(tuple(output.shape), (2, cfg["model"].get("output_features", 640)))
                output.square().mean().backward()
                for name, parameter in model.named_parameters():
                    if name.endswith(".bias"):
                        self.assertFalse(parameter.requires_grad)
                        self.assertIsNone(parameter.grad)
                    else:
                        self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertTrue(all(q.updates.item() == 1 for q in model.activation_quantizers.values()))
        for weights, activations in pairs:
            with self.subTest(weights=weights, activations=activations):
                simple = QATModel(nn.Sequential(nn.Linear(4, 2), nn.ReLU()), weights, activations)
                simple(torch.randn(3, 4)).sum().backward()
                self.assertEqual(simple.activation_quantizers["input"].bits, activations)
                self.assertEqual(simple.network.get_submodule("0").weight_quantizer.bits, weights)

    def test_residual_quantizer_placement_and_per_layer_widths(self):
        model = QATModel(
            build_model(config()), 8, 8,
            weight_overrides={"stacks.1.shortcut": 2},
            activation_overrides={"stacks_1_second_0": 4, "add_1": 16},
        )
        graph = {node.target: node for node in model.network.graph.nodes if node.op == "call_module"}
        branch = graph["activation_quantizers.stacks_1_second_0"]
        projection = graph["activation_quantizers.stacks_1_shortcut"]
        self.assertEqual(tuple(next(iter(branch.users)).args), (branch, projection))
        self.assertEqual(graph["activation_quantizers.add_1"].args, (graph["stacks.1.relu"],))
        self.assertEqual(model.activation_quantizers["add_1"].bits, 16)
        self.assertEqual(model.network.get_submodule("stacks.1.shortcut").weight_quantizer.bits, 2)
        with self.assertRaisesRegex(ValueError, "Unknown QAT"):
            QATModel(build_model(config()), 8, 8, activation_overrides={"missing": 4})
        restored = QATModel(build_model(config()), 8, 8)
        with self.assertRaisesRegex(ValueError, "bit widths"):
            restored.load_state_dict(model.state_dict())

    def test_reference_validation_leaves_all_quantization_state_frozen(self):
        cfg = config()
        model = QATModel(build_model(cfg), 4, 8)
        x = torch.randn(3, *cfg["dataset"]["input_shape"])
        model(x)
        state = deepcopy(model.state_dict())
        dataset = TensorDataset(100 * x, torch.zeros(len(x), dtype=torch.long))
        self.assertIn(evaluator(cfg, SimpleNamespace(datasets={"validation": dataset}))(model, "validation"),
                      (0.0, 1 / 3, 2 / 3, 1.0))
        self.assertTrue(model.training)
        assert_nested_equal(self, state, model.state_dict())

    def test_config_records_week2_recipes_and_preserves_week1_contract(self):
        for path, epochs, batch in zip(MODELS, (30, 10, 20, 20, 15), (128, 100, 512, 64, 256), strict=True):
            fp32 = config(path)
            qat = recipe(name=path)
            self.assertIs(validate_config(qat), qat)
            self.assertEqual(qat["training"]["epochs"], epochs)
            self.assertEqual(qat["training"]["batch_size"], batch)
            self.assertEqual(qat["training"]["optimizer"]["lr"], 0.01 if epochs == 30 else 1e-4)
            self.assertEqual(qat["training"]["loss"], fp32["training"]["loss"])
            self.assertNotEqual(scientific_hash(qat), scientific_hash(fp32))
            self.assertNotEqual(scientific_hash(qat), scientific_hash(recipe(8, name=path)))
            qat["training"]["epochs"] = 1
            with self.assertRaises(ConfigurationError):
                validate_config(qat)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "qat.yaml"
            path.write_text(f"extends: {ROOT / 'configs' / MODELS[0]}\nqat:\n  weight_bits: 4\n  activation_bits: 8\n")
            self.assertEqual(load_config(path), recipe())

    def test_initializer_verifies_fp32_digest_seed_and_fingerprints(self):
        fp32 = config()
        source = build_model(fp32)
        x = torch.randn(2, *fp32["dataset"]["input_shape"])
        fixture = TensorDataset(x, torch.zeros(len(x), dtype=torch.long))
        bundle = SimpleNamespace(train=fixture, split_sha256="split", preprocess_sha256="preprocess")
        identity = {
            "seed": 2, "scientific_sha256": scientific_hash(fp32), "is_synthetic": False,
            "split_sha256": "split", "preprocess_sha256": "preprocess",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            save_checkpoint(path, {
                "identity": identity, "model": source.state_dict(),
                "state": {"epoch": 2, "best_epoch": 2, "status": "running"},
            })
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            components = qat_components(recipe(), bundle, seed=2, checkpoint=path, checkpoint_sha256=digest)
            self.assertEqual(components.initial_fp32_sha256, digest)
            self.assertEqual(int(components.model.clipping_epoch), 0)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                qat_components(recipe(), bundle, seed=2, checkpoint=path, checkpoint_sha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "matching validation-selected seed"):
                qat_components(recipe(), bundle, seed=0, checkpoint=path, checkpoint_sha256=digest)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)


class QATRecoveryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def session(self, root, resume=None):
        cfg = recipe()
        components = qat_components(cfg, None, seed=0, synthetic=True, resume=resume)
        evaluate = components.evaluate

        def validation_only(model, split):
            self.assertEqual(split, "validation")
            return evaluate(model, split)

        components.evaluate = validation_only
        return TrainingSession(
            cfg, components, repo_root=ROOT, output_root=root, seed=0, device="cpu",
            resume=resume, tracker=MemoryTracker(), is_synthetic=True, diagnostic_epochs=2,
        )

    def test_resume_mid_epoch_and_after_last_batch_preserves_all_qat_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full = self.session(root / "full")
            self.assertEqual(full.run(install_signal_handlers=False)["status"], "diagnostic_complete")
            baseline = load_checkpoint(full.last_path)
            for step in (1, 2):
                with self.subTest(stop_after_steps=step):
                    partial = self.session(root / f"resume-{step}")
                    self.assertEqual(partial.run(stop_after_steps=step, install_signal_handlers=False)["status"], "paused")
                    saved = load_checkpoint(partial.last_path)
                    self.assertEqual(saved["model"]["clipping_epoch"].item(), 0)
                    self.assertEqual(saved["model"]["network.activation_quantizers.input.updates"].item(), step)
                    resumed = self.session(partial.output_root, partial.last_path)
                    assert_nested_equal(self, saved["model"], resumed.model.state_dict())
                    result = resumed.run(install_signal_handlers=False)
                    self.assertEqual(result["status"], "diagnostic_complete")
                    self.assertIsNone(result["test_metric"])
                    final = load_checkpoint(resumed.last_path)
                    for key in ("model", "optimizer", "scheduler", "sampler", "loader_rng", "rng"):
                        assert_nested_equal(self, baseline[key], final[key])
                    self.assertEqual(final["model"]["clipping_epoch"].item(), 2)
                    self.assertEqual(final["model"]["network.activation_quantizers.input.updates"].item(), 4)
                    assert_nested_equal(
                        self, load_checkpoint(full.best_path)["model"], load_checkpoint(resumed.best_path)["model"],
                    )
                    self.assertFalse((resumed.run_dir / "test_evaluation.json").exists())
                    self.assertEqual(self.loss_trace(full), self.loss_trace(resumed))

    @staticmethod
    def loss_trace(session):
        path = session.output_root / "logs" / session.run_id / "events.jsonl"
        events = [json.loads(line) for line in path.read_text().splitlines()]
        return [row["loss"] for row in events if row["event"] == "step"]

    def test_qat_cli_checkpoints_restore_in_a_fresh_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "qat.yaml"
            path.write_text(f"extends: {ROOT / 'configs' / MODELS[0]}\nqat:\n  weight_bits: 4\n  activation_bits: 8\n")
            base = [sys.executable, "-B", str(ROOT / "train.py"), "--config", str(path),
                    "--seed", "0", "--device", "cpu", "--diagnostic-epochs", "1", "--smoke-test"]

            def cli(output, *flags):
                proc = subprocess.run(
                    [*base, "--output-root", str(output), *flags],
                    cwd=ROOT, capture_output=True, text=True, timeout=35,
                    env={**os.environ, "OMP_NUM_THREADS": "1"},
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                return json.loads(proc.stdout)

            baseline = cli(root / "baseline")
            partial = cli(root / "restart", "--stop-after-steps", "1")
            self.assertEqual(partial["status"], "paused")
            resumed = cli(root / "restart", "--resume", partial["checkpoint"])
            self.assertEqual(resumed["status"], "diagnostic_complete")
            baseline_state = load_checkpoint(baseline["checkpoint"])
            resumed_state = load_checkpoint(resumed["checkpoint"])
            for key in ("model", "optimizer", "scheduler", "sampler", "loader_rng", "rng"):
                assert_nested_equal(self, baseline_state[key], resumed_state[key])
