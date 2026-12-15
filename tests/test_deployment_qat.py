"""Regression tests for CPU deployment-aware fake quantization."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import TensorDataset

from common import ROOT, assert_nested_equal, config
from tinyfault.integer import IntegerSimulator
from tinyfault.integer.operators import Domain
from tinyfault.models import build_model
from tinyfault.qat.config import resolve_qat_config
from tinyfault.qat.deployment import DeploymentForward, _stored_codes
from tinyfault.qat.model import QATModel
from tinyfault.training.checkpoint import load_checkpoint
from tinyfault.training.engine import Components, TrainingSession
from tinyfault.utils.precision import configure_fp32
from tinyfault.utils.seeds import seed_everything


def recovery_fixture(output, resume):
    configure_fp32()
    seed_everything(0)
    frozen = config("m3_autoencoder.yaml")
    cfg = resolve_qat_config({**frozen, "qat": {"weight_bits": 4, "activation_bits": 8}})
    model = QATModel(build_model(frozen), **cfg["qat"])
    model.deployment_forward = DeploymentForward("M3")
    x = torch.randn(513, 640, generator=torch.Generator().manual_seed(17))
    data = TensorDataset(x, x)
    components = Components(model, data, lambda *_: 0.5, "synthetic", "fixture",
                            integer_evaluate=lambda *_: 0.5, test_split_sha256="held-out-fixture")
    return TrainingSession(cfg, components, repo_root=ROOT, output_root=output, seed=0, resume=resume,
                           is_synthetic=True, smoke_epochs=2)


def lane(quantizer, scale, zero):
    quantizer.scale.fill_(scale)
    quantizer.zero_point.fill_(zero)
    quantizer.updates.fill_(1)


class DeploymentForwardTests(unittest.TestCase):
    def setUp(self):
        configure_fp32()
        seed_everything(4)
        torch.set_num_threads(1)

    def test_signed_pool_rounding_requantization_and_saturation(self):
        operator = nn.AdaptiveAvgPool1d(1)
        domain = Domain(8, 1.0, -8)
        output = Domain(8, 1.0, -8)
        x = torch.tensor([[[-2, -1]], [[1, 2]], [[-1, 1]]], dtype=torch.int8)
        observed = _stored_codes(operator, domain, output, x, "gap")
        self.assertTrue(torch.equal(observed, torch.tensor([[[-2]], [[2]], [[0]]], dtype=torch.int8)))

        input_domain = Domain(8, 0.5, -8)
        output_domain = Domain(8, 0.125, -100, relu=True)
        x = torch.tensor([[[-128, -127]], [[127, 127]], [[-2, -1]]], dtype=torch.int8)
        observed = _stored_codes(operator, input_domain, output_domain, x, "gap")
        self.assertTrue(torch.equal(observed, torch.tensor([[[-100]], [[127]], [[-76]]], dtype=torch.int8)))

    def test_gap_backward_paths_preserve_the_average_gradient(self):
        model = QATModel(nn.Sequential(nn.AdaptiveAvgPool1d(1)), 8, 8).eval()
        observers = list(model.activation_quantizers.values())
        lane(observers[0], .5, -8)
        lane(observers[1], .125, -100)
        inputs = torch.tensor([[[.5, 1., 2., 3.]]]).requires_grad_()
        reference = model(inputs)
        reference.sum().backward()
        original_gradient = inputs.grad.clone()
        inputs.grad.zero_()
        model.deployment_forward = DeploymentForward("M5")
        corrected = model(inputs)
        corrected.sum().backward()
        self.assertFalse(torch.equal(reference, corrected))
        self.assertTrue(torch.equal(inputs.grad, torch.full_like(inputs, .25)))
        self.assertTrue(torch.equal(inputs.grad, original_gradient))
        self.assertEqual([int(o.updates) for o in observers], [1, 1])

    def test_both_profiles_match_d2_at_final_storage_for_m3_and_m5(self):
        for name in ("m3_autoencoder.yaml", "m5_mitbih_cnn.yaml"):
            frozen = config(name)
            for width in (4, 8):
                with self.subTest(model=name, weights=width):
                    x = torch.randn(11, *frozen["dataset"]["input_shape"])
                    model = QATModel(build_model(frozen), width, 8)
                    with torch.no_grad():
                        model(x)
                    model.eval()
                    d2 = IntegerSimulator(model, frozen["dataset"]["input_shape"])
                    target = d2.run(d2.encode_input(x))
                    model.deployment_forward = DeploymentForward(frozen["model"]["id"])
                    before = copy.deepcopy(model.state_dict())
                    site = d2.output_edge.storage_site.rsplit(".", 1)[-1]
                    with torch.no_grad():
                        once = model(x)
                        twice = model(x)
                        self.assertTrue(torch.equal(once, twice))
                        self.assertTrue(torch.equal(model.activation_quantizers[site].encode(once), target))
                        self.assertTrue(torch.equal(once, torch.cat([model(x[:2]), model(x[2:])])))
                    assert_nested_equal(self, before, model.state_dict())

    def test_decoder_dense_ste_preserves_input_and_weight_gradient(self):
        network = nn.Sequential(nn.Linear(4, 3))
        model = QATModel(network, 8, 8).eval()
        for observer in model.activation_quantizers.values():
            lane(observer, .03125, 0)
        weight = model.network.get_submodule("0").affine.weight
        value = torch.randn(3, 4).requires_grad_()
        legacy = model(value)
        before = torch.autograd.grad(legacy.sum(), (value, weight))
        model.deployment_forward = DeploymentForward("M3")
        corrected = model(value)
        after = torch.autograd.grad(corrected.sum(), (value, weight))
        for a, b in zip(before, after, strict=True):
            self.assertTrue(torch.equal(a, b))

    def test_observer_updates_once_per_operator_and_has_no_new_checkpoint_buffers(self):
        net = QATModel(nn.Sequential(nn.Linear(3, 2), nn.ReLU()), 4, 8)
        state_keys = set(net.state_dict())
        net.deployment_forward = DeploymentForward("M3")
        net(torch.tensor([[1., 2., 3.], [-2., 3., -1.]])).sum().backward()
        self.assertEqual(set(net.state_dict()), state_keys)
        self.assertEqual([int(o.updates) for o in net.activation_quantizers.values()], [1, 1])
        self.assertTrue(torch.isfinite(next(net.parameters()).grad).all())

    def test_m4_keeps_the_existing_path(self):
        frozen = config("m4_har_cnn.yaml")
        x = torch.randn(5, *frozen["dataset"]["input_shape"])
        model = QATModel(build_model(frozen), 4, 8)
        with torch.no_grad():
            model(x)
            model.eval()
            self.assertTrue(torch.equal(model(x), model.network(x)))
        with self.assertRaisesRegex(ValueError, "scoped"):
            DeploymentForward("M4")

    def test_checkpoint_mode_and_exact_fresh_process_recovery(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            full = recovery_fixture(root / "full", None)
            full.run(install_signal_handlers=False)
            partial = recovery_fixture(root / "partial", None)
            partial.run(stop_after_steps=1, install_signal_handlers=False)
            env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
            subprocess.run([sys.executable, str(Path(__file__).resolve()), str(root / "partial"),
                            str(partial.last_path)], cwd=ROOT, env=env, check=True, capture_output=True)
            decoded = load_checkpoint(partial.last_path)
            original = load_checkpoint(full.last_path)
            self.assertEqual(decoded["identity"]["qat_deployment_forward"], DeploymentForward("M3").identity)
            for key in ("model", "optimizer", "scheduler", "sampler", "rng", "loader_rng"):
                assert_nested_equal(self, original[key], decoded[key])
            for key in ("global_step", "best_metric", "best_epoch", "test_metric"):
                self.assertEqual(original["state"][key], decoded["state"][key])
            ledger = json.loads(partial.test_ledger_path.read_text())
            self.assertEqual(ledger["status"], "complete")


if __name__ == "__main__":
    recovery_fixture(Path(sys.argv[1]), Path(sys.argv[2])).run(install_signal_handlers=False)
