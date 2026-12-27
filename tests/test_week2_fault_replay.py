"""Replay placement, sparse record accounting and clean state on synthetic input."""
import unittest

import numpy as np
import torch
from torch import fx, nn

from d2_extended_reference import StaticReference
from week2_fault_replay import replay_trial


class ActivationFakeQuantizer(nn.Module):
    bits = 4
    updates = 1
    scale = 1.0
    zero_point = 0


class BiasLayer(nn.Module):
    bits = 4

    def __init__(self):
        super().__init__()
        self.affine = nn.Linear(64, 2, bias=False)
        self.affine.weight.detach().fill_(1.0)
        self.register_buffer("codes", torch.tensor([3, -2]))
        self.register_buffer("scale", torch.tensor(0.5))


def model_for(profile, layer):
    graph = fx.Graph()
    node = graph.call_module("site", (graph.placeholder("features"),))
    graph.output(node)
    model = nn.Module()
    model.profile = profile
    model.body = fx.GraphModule({"site": layer}, graph)
    return model.eval()


class FaultReplayTest(unittest.TestCase):
    def test_transient_activation_replay(self):
        model = model_for("A4", ActivationFakeQuantizer())
        x = np.array([[1.0] * 64, [-1.0] * 64], dtype=np.float32)
        args = (model, x, ("x", "y"), 2027, "A", "0.1", 2)
        clean, faulty, sites = replay_trial(*args)
        _, repeat, repeated = replay_trial(*args)
        np.testing.assert_array_equal(clean, x)
        np.testing.assert_array_equal(faulty, repeat)
        self.assertEqual(sites, repeated)
        self.assertEqual(sites["site"]["eligible_bits"], 512)
        for row in sites["site"]["changes"]:
            index = {"x": 0, "y": 1}[row["sample_id"]]
            for position, old, new, mask in zip(
                row["indices"], row["original"], row["modified"], row["xor_mask"], strict=True
            ):
                self.assertEqual((old ^ new) & 15, mask)
                self.assertEqual(new, faulty[index, position])

    def test_persistent_bias_replay_preserves_clean(self):
        model = model_for("B4", BiasLayer())
        x = np.zeros((2, 64), dtype=np.float32)
        clean, faulty, sites = replay_trial(model, x, ("x", "y"), 2027, "B", "0.5", 2)
        np.testing.assert_array_equal(clean, StaticReference(model)(x))
        np.testing.assert_array_equal(faulty[0], faulty[1])
        self.assertEqual(sites["site"]["eligible_bits"], 8)
        self.assertTrue(sites["site"]["changes"])
        self.assertIsNone(sites["site"]["changes"][0]["sample_id"])

    def test_ineligible_role_and_fixture_mismatch(self):
        model = model_for("A4", ActivationFakeQuantizer())
        x = np.ones((1, 1), dtype=np.float32)
        with self.assertRaises(ValueError):
            replay_trial(model, x, ("x",), 2027, "B", "0.001", 2)
        with self.assertRaises(ValueError):
            replay_trial(model, x, (), 2027, "A", "0.001", 2)
