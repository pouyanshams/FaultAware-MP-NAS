"""M2 preserves its training path and matches certified D2 storage in evaluation."""

import copy
import unittest

import torch
from torch import nn

from common import assert_nested_equal, config
from tinyfault.integer import IntegerSimulator
from tinyfault.models import build_model
from tinyfault.models.reference import SameConv2d
from tinyfault.qat.deployment import DeploymentForward, _DeploymentInterpreter
from tinyfault.qat.model import QATModel
from tinyfault.utils.precision import configure_fp32


class M2DeploymentTests(unittest.TestCase):
    def setUp(self):
        configure_fp32()
        torch.set_num_threads(1)
        torch.manual_seed(13)

    def test_train_preserves_dropout_observers_and_gradients(self):
        cfg = config("m2_dscnn.yaml")
        net = QATModel(build_model(cfg), 4, 8)
        with_mode = copy.deepcopy(net)
        with_mode.deployment_forward = DeploymentForward("M2")
        features = torch.randn(2, *cfg["dataset"]["input_shape"])
        torch.manual_seed(31)
        baseline = net(features)
        baseline.sum().backward()
        after_legacy = torch.get_rng_state()
        torch.manual_seed(31)
        observed = with_mode(features)
        observed.sum().backward()
        self.assertTrue(torch.equal(baseline, observed))
        self.assertTrue(torch.equal(after_legacy, torch.get_rng_state()))
        assert_nested_equal(self, net.state_dict(), with_mode.state_dict())
        for legacy, corrected in zip(net.parameters(), with_mode.parameters(), strict=True):
            assert_nested_equal(self, legacy.grad, corrected.grad)

    def test_stride_group_padding_and_gap_match_all_d2_boundaries(self):
        cfg = config("m2_dscnn.yaml")
        x = torch.randn(3, *cfg["dataset"]["input_shape"])
        for width in (4, 8):
            with self.subTest(width=width), torch.no_grad():
                model = QATModel(build_model(cfg), width, 8)
                model(x)
                model.eval()
                mode = DeploymentForward("M2")
                model.deployment_forward = mode
                before = copy.deepcopy(model.state_dict())
                simulator = IntegerSimulator(model, cfg["dataset"]["input_shape"])
                codes = {}
                simulator.run(simulator.encode_input(x), capture=codes)
                forward = _DeploymentInterpreter(model.network, mode)
                out = forward.run(x)
                self.assertTrue(torch.equal(model(x), out))
                for node, (_, stored) in forward.stored.items():
                    self.assertTrue(torch.equal(stored, codes[node.target]))
                self.assertTrue(torch.equal(out, torch.cat([model(x[:1]), model(x[1:])])))
                assert_nested_equal(self, before, model.state_dict())

    def test_evaluation_ste_preserves_local_float_affine_gradient(self):
        net = QATModel(nn.Sequential(SameConv2d(2, 2, 3, groups=2, stride=2), nn.Dropout(.75)), 8, 8)
        x = torch.randn(2, 2, 7, 8).requires_grad_()
        with torch.no_grad():
            net(x)
        net.eval()
        weight = net.network.get_submodule("0").affine.weight
        prior = torch.autograd.grad(net(x).sum(), (x, weight))
        net.deployment_forward = DeploymentForward("M2")
        after = torch.autograd.grad(net(x).sum(), (x, weight))
        for original, corrected in zip(prior, after, strict=True):
            self.assertTrue(torch.equal(original, corrected))
