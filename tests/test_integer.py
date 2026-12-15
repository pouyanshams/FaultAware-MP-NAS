"""CPU golden vectors and frozen-graph tests, with no QAT optimizer steps."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from common import assert_nested_equal, config
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

from tinyfault.config import config_hash
from tinyfault.integer import IntegerSimulator
from tinyfault.integer.arithmetic import (
    I32_MAX, I32_MIN, IntegerExecutionError, Site, checked_add, checked_left_shift,
    multiply_by_quantized_multiplier, quantize_multiplier, rounding_divide_by_pot,
    saturating_rounding_doubling_high_mul,
)
from tinyfault.integer.operators import Add, Affine, Domain, Pool
from tinyfault.integer.validation import evaluate_validation, load_validation_checkpoint, ranking_agreement
from tinyfault.models import build_model
from tinyfault.models.reference import SameConv2d
from tinyfault.qat.config import resolve_qat_config
from tinyfault.qat.model import QATAffine, QATModel
from tinyfault.training.checkpoint import save_checkpoint
from tinyfault.utils.seeds import seed_everything


MODELS = ("m1_resnet8.yaml", "m2_dscnn.yaml", "m3_autoencoder.yaml",
          "m4_har_cnn.yaml", "m5_mitbih_cnn.yaml")


def i32(values):
    return torch.tensor(values, dtype=torch.int32)


def fixed_affine(module, weights, bias, scales, bits=8):
    layer = QATAffine(module, bits)
    with torch.no_grad():
        scale = torch.tensor(scales, dtype=torch.float32)
        layer.weight_quantizer.scale.copy_(scale)
        layer.affine.weight.copy_(torch.tensor(weights).reshape_as(module.weight) *
                                  scale.view(-1, *([1] * (module.weight.ndim - 1))))
        layer.affine.bias.copy_(torch.tensor(bias, dtype=torch.float32))
    return layer


def frozen_model(cfg, x, w, a):
    model = QATModel(build_model(cfg), w, a)
    with torch.no_grad():
        model(x)
    return model.eval()


class ArithmeticTests(unittest.TestCase):
    def test_high_multiply_ties_and_saturation(self):
        half = 1 << 30
        result = saturating_rounding_doubling_high_mul(
            i32([1, -1, 3, -3, I32_MIN, I32_MAX, I32_MIN]),
            i32([half, half, half, half, I32_MIN, I32_MAX, I32_MAX]),
        )
        self.assertEqual(result.tolist(), [1, 0, 2, -1, I32_MAX, I32_MAX - 1, I32_MIN + 1])

    def test_rounding_right_shift_and_double_rounding(self):
        self.assertEqual(rounding_divide_by_pot(i32([-3, -1, 1, 3, I32_MIN, I32_MAX]),
                                               i32([1, 1, 1, 1, 31, 31])).tolist(),
                         [-2, -1, 1, 2, -1, 1])
        # Round(1 * 0.25) would be zero with a single rounding.
        self.assertEqual(multiply_by_quantized_multiplier(i32([1, -1, 3, -3]),
                        i32(1 << 30), i32(-1)).tolist(), [1, 0, 1, -1])
        self.assertEqual(multiply_by_quantized_multiplier(i32([4, -4]),
                        i32(1 << 30), i32(2)).tolist(), [8, -8])
        self.assertEqual(quantize_multiplier(1.0), (1 << 30, 1))
        self.assertEqual(quantize_multiplier(2**-40), (0, 0))
        with self.assertRaises(ValueError):
            quantize_multiplier(2**30)

    def test_checked_limits_and_diagnostic_context(self):
        site = Site("conv01", ("beat-42",))
        self.assertEqual(checked_left_shift(i32([-1073741824, 1073741823]), i32(1), site).tolist(),
                         [I32_MIN, I32_MAX - 1])
        self.assertEqual(checked_add(i32([I32_MIN, I32_MAX]), i32(0), site, "bias_add").tolist(),
                         [I32_MIN, I32_MAX])
        for left, right in ((I32_MIN, -1), (I32_MAX, 1)):
            with self.assertRaises(IntegerExecutionError) as error:
                checked_add(i32([[0, left]]), i32([[0, right]]), site, "bias_add")
            self.assertEqual(error.exception.diagnostic, {
                "status": "unsupported", "layer": "conv01", "channel": 1, "sample": "beat-42",
                "operation": "bias_add", "operands": {"left": left, "right": right},
            })
        with self.assertRaisesRegex(IntegerExecutionError, "left_shift"):
            checked_left_shift(i32([[1073741824]]), i32(1), site)
        with self.assertRaisesRegex(IntegerExecutionError, "negative_multiplier"):
            multiply_by_quantized_multiplier(i32(0), i32(-1), i32(0))


class OperatorTests(unittest.TestCase):
    def test_dense_zero_points_bias_scales_per_channel_and_clamping(self):
        qat = fixed_affine(nn.Linear(2, 2), [[3, -1], [-1, 2]], [0.25, -0.25], [0.25, 0.5], bits=4)
        for relu, negative in ((False, -5), (True, 2)):
            affine = Affine(qat, Domain(4, 0.5, -2), Domain(4, 0.25, 2, relu), (2,), "dense")
            self.assertEqual(affine.bias.tolist(), [2, -1])
            self.assertEqual(affine.bias.dtype, torch.int32)
            self.assertEqual(affine.requant.shift.tolist(), [0, 1])
            affine.certify(Site("dense"))
            x = torch.tensor([[0, -4], [5, -6]], dtype=torch.int8)
            result = affine(x, Site("dense"), True)
            self.assertEqual(result.tolist(), [[7, negative], [7, 2 if relu else -8]])
            self.assertTrue(torch.equal(result, affine(x, Site("dense"), False)))

    def test_same_upper_padding_uses_input_zero_point(self):
        qat = fixed_affine(SameConv2d(1, 1, 2, stride=2), [1, 1, 1, 1], [0], [1], bits=2)
        affine = Affine(qat, Domain(8, 1, 3), Domain(8, 1, 0), (1, 3, 3), "stem")
        x = torch.tensor([[[[4, 5, 6], [7, 8, 9], [10, 11, 12]]]], dtype=torch.int8)
        self.assertEqual(affine.geometry.pads, ((0, 1), (0, 1)))
        self.assertEqual(affine(x, Site("stem"), True).tolist(), [[[[12, 9], [15, 9]]]])

    def test_depthwise_channel_order_and_temporal_convolution(self):
        depthwise = fixed_affine(SameConv2d(2, 2, (1, 2), groups=2),
                                 [1, -1, -1, 1], [0, 0], [1, 1])
        affine = Affine(depthwise, Domain(8, 1, 0), Domain(8, 1, 0), (2, 1, 3), "depthwise")
        x = torch.tensor([[[[2, 3, 5]], [[8, 6, 3]]]], dtype=torch.int8)
        expected = [[[[-1, -2, 5]], [[-2, -3, -3]]]]
        self.assertEqual(affine(x, Site("depthwise"), True).tolist(), expected)
        self.assertEqual(affine(x, Site("depthwise"), False).tolist(), expected)
        qat = fixed_affine(nn.Conv1d(1, 1, 3, padding=1), [1, 2, 3], [0], [1])
        conv = Affine(qat, Domain(8, 1, -1), Domain(8, 1, 0), (1, 3), "conv1d")
        self.assertEqual(conv(torch.tensor([[[0, 1, 2]]], dtype=torch.int8), Site("conv1d"), True).tolist(),
                         [[[8, 14, 8]]])

    def test_residual_requantization_and_pool_lattices(self):
        add = Add(Domain(4, 0.25, -2), Domain(8, 0.5, 3), Domain(4, 0.25, 1, True), (2,), "add")
        add.certify(Site("add"))
        a = torch.tensor([[0, -5]], dtype=torch.int8)
        b = torch.tensor([[6, 2]], dtype=torch.int8)
        # Real sums are +2 and -1.25. Clamp after adding the output zero point.
        self.assertEqual(add((a, b), Site("add"), True).tolist(), [[7, 1]])
        average = Pool(nn.AdaptiveAvgPool1d(1), Domain(4, 2.0, 3), Domain(8, 1.0, -1),
                       (2, 2), "average", average=True)
        average.certify(Site("average"))
        x = torch.tensor([[[0, 1], [-4, -3]]], dtype=torch.int8)
        # Raw averages +0.5 and -3.5 round to 1 and -4 before rescaling.
        self.assertEqual(average(x, Site("average"), True).tolist(), [[[-5], [-15]]])
        self.assertTrue(torch.equal(average(x, Site("average"), True), average(x, Site("average"), False)))
        maxpool = Pool(nn.MaxPool1d(2), Domain(8, 1, 0), Domain(8, 1, 0), (1, 4), "max", average=False)
        self.assertEqual(maxpool(torch.tensor([[[-5, -2, 3, 0]]], dtype=torch.int8),
                                 Site("max"), True).tolist(), [[[-2, 3]]])

    def test_a16_uncertified_diagnostic_and_actual_dot_product_overflow(self):
        layer = nn.Linear(640, 1, bias=True)
        with torch.no_grad():
            layer.weight.fill_(-127)
            layer.bias.zero_()
        qat = QATModel(nn.Sequential(layer), 8, 16).eval()
        for observer in qat.activation_quantizers.values():
            observer.updates.fill_(1)
        simulator = IntegerSimulator(qat, (640,))
        self.assertEqual(simulator.certification["status"], "uncertified")
        self.assertEqual(simulator.certification["violations"][0]["operation"], "dot_product_bound")
        zeros = torch.zeros((1, 640), dtype=torch.int16)
        with self.assertRaises(IntegerExecutionError) as error:
            simulator.run(zeros)
        self.assertEqual(error.exception.status, "uncertified")
        self.assertEqual(simulator.run(zeros, allow_uncertified=True).tolist(), [[0]])
        with self.assertRaises(IntegerExecutionError) as error:
            simulator.run(torch.full_like(zeros, -32767), allow_uncertified=True, sample_ids=["window"])
        diag = error.exception.diagnostic
        self.assertEqual((diag["status"], diag["layer"], diag["channel"], diag["sample"], diag["operation"]),
                         ("unsupported", "0", 0, "window", "accumulate[516]"))
        self.assertEqual(diag["operands"], {"left": 516 * 32767 * 127, "right": 32767 * 127})

    def test_a16_reduction_and_mixed_residual_certification(self):
        pool = Pool(nn.AdaptiveAvgPool1d(1), Domain(16, 1, 0), Domain(16, 1, 0),
                    (1, 65539), "average", average=True)
        with self.assertRaisesRegex(IntegerExecutionError, "pool_reduction_bound"):
            pool.certify(Site("average"))
        add = Add(Domain(16, 1, 0), Domain(8, 1, 0), Domain(8, 1, 0), (1,), "add")
        with self.assertRaisesRegex(IntegerExecutionError, "residual_input_shift_bound"):
            add.certify(Site("add"))
        with self.assertRaises(IntegerExecutionError) as error:
            add((torch.tensor([[32767]], dtype=torch.int16), torch.zeros((1, 1), dtype=torch.int8)),
                Site("add", ("input-id",)), False)
        self.assertEqual(error.exception.diagnostic["sample"], "input-id")
        self.assertEqual(error.exception.diagnostic["operation"], "left_shift")


class GraphTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        seed_everything(0)

    def test_all_five_actual_graphs_q1_q2_and_a16(self):
        for name in MODELS:
            cfg = config(name)
            x = torch.randn(2, *cfg["dataset"]["input_shape"])
            for weight, activation in ((8, 8), (4, 8), (8, 16)):
                with self.subTest(model=name, weight=weight, activation=activation):
                    model = frozen_model(cfg, x, weight, activation)
                    simulator = IntegerSimulator(model, x.shape[1:])
                    if activation == 8:
                        self.assertEqual(simulator.certification["status"], "certified")
                    capture = {}
                    codes = simulator.encode_input(x)
                    result = simulator.run(codes, allow_uncertified=True, capture=capture)
                    self.assertEqual(tuple(result.shape), (2, cfg["model"].get("output_features", 640)))
                    self.assertEqual(result.dtype, torch.int16 if activation == 16 else torch.int8)
                    self.assertTrue(all(v.dtype in (torch.int8, torch.int16) for v in capture.values()))
                    self.assertEqual(set(simulator.domains), {n for n in capture if n.startswith("activation_quantizers.")})
                    self.assertTrue(torch.equal(result[:1], simulator.run(codes[:1], allow_uncertified=True)))

    def test_all_width_pairs_and_quantization_identity(self):
        x = torch.tensor([[1.0, -1.0]])
        for weight in (2, 4, 8):
            for activation in (4, 8, 16):
                model = QATModel(nn.Sequential(nn.Linear(2, 3), nn.ReLU()), weight, activation)
                model(x)
                model.eval()
                simulator = IntegerSimulator(model, (2,))
                actual = simulator.run(simulator.encode_input(x))
                self.assertTrue(torch.all(actual >= simulator.output_domain.zero))
                self.assertEqual(simulator.quantization_sha256, IntegerSimulator(model, (2,)).quantization_sha256)
                model.activation_quantizers["input"].scale.mul_(2)
                self.assertNotEqual(simulator.quantization_sha256, IntegerSimulator(model, (2,)).quantization_sha256)

    def test_mixed_width_graph_and_frozen_observer_check(self):
        model = QATModel(nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 2)),
                         8, 8, weight_overrides={"0": 2}, activation_overrides={"input": 16, "_0": 4})
        x = torch.tensor([[2.0, -1.0]])
        model(x)
        with self.assertRaisesRegex(IntegerExecutionError, "observers_must_be_frozen"):
            IntegerSimulator(model, (2,))
        simulator = IntegerSimulator(model.eval(), (2,))
        capture = {}
        simulator.run(simulator.encode_input(x), capture=capture)
        self.assertEqual(capture["activation_quantizers.input"].dtype, torch.int16)
        self.assertTrue((capture["activation_quantizers._0"] <= 7).all())
        with self.assertRaisesRegex(IntegerExecutionError, "input_code_range"):
            simulator.run(torch.tensor([[-32768, 0]], dtype=torch.int16))
        # The compiled integer path is independent of the D1 executable graph.
        from unittest.mock import patch

        with patch.object(model.network, "forward", side_effect=AssertionError("float graph called")):
            self.assertEqual(simulator.run(simulator.encode_input(x)).dtype, torch.int8)

    def test_invalid_d1_bias_parameters_are_unsupported(self):
        model = QATModel(nn.Sequential(nn.Linear(2, 1)), 8, 8)
        with torch.no_grad():
            model(torch.ones((1, 2)))
            model.network.get_submodule("0").affine.bias.fill_(1e31)
        with self.assertRaises(IntegerExecutionError) as error:
            IntegerSimulator(model.eval(), (2,))
        self.assertEqual(error.exception.status, "unsupported")
        self.assertEqual(error.exception.diagnostic["layer"], "0")
        self.assertEqual(error.exception.diagnostic["channel"], 0)
        self.assertIn("int32", error.exception.diagnostic["operands"]["reason"])


class ValidationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        seed_everything(0)

    @staticmethod
    def bundle(dataset):
        return SimpleNamespace(
            datasets={"validation": dataset},
            manifest={"splits": {"validation": [f"val/{i}" for i in range(len(dataset))]}},
            split_sha256="split", preprocess_sha256="preprocess",
        )

    def test_lowest_tied_class_and_observer_freeze(self):
        cfg = config(MODELS[0])
        x = torch.ones((3, 4))
        model = QATModel(nn.Sequential(nn.Linear(4, 10)), 8, 8)
        with torch.no_grad():
            model.network.get_submodule("0").affine.weight.zero_()
            model.network.get_submodule("0").affine.bias.zero_()
            model.refresh_weight_clipping(1)
            model(x)
        model.eval()
        before = {n: v.clone() if isinstance(v, torch.Tensor) else v for n, v in model.state_dict().items()}
        cfg["dataset"]["input_shape"] = [4]
        result = evaluate_validation(cfg, self.bundle(TensorDataset(x, torch.tensor([0, 0, 1]))), model)
        self.assertEqual(result["integer_metric"], 2 / 3)
        self.assertEqual(result["prediction_agreement"], 1)
        self.assertTrue(result["meets_d2"])
        assert_nested_equal(self, before, model.state_dict())

    def test_pair_ranking_ties_and_per_machine_weights(self):
        machines = ["01"] * 3 + ["02"] * 2 + ["03"] * 2 + ["04"] * 2
        labels = [0, 1, 1, 0, 1, 0, 1, 0, 1]
        ref = [1, 1, 2, 0, 1, 0, 1, 1, 0]
        candidate = [1, 0, 2, 0, 1, 0, 1, 0, 1]
        result = ranking_agreement(machines, labels, ref, candidate)
        self.assertEqual(result, {"01": 0.5, "02": 1.0, "03": 1.0, "04": 0.0})
        self.assertEqual(np.mean(list(result.values())), 0.625)

    def test_clip_reconstruction_validation_preserves_machine_auc(self):
        class Clips:
            machine_ids = np.repeat(["01", "02", "03", "04"], 2)
            labels = np.tile([0, 1], 4)

            def __len__(self):
                return len(self.labels)

            def __getitem__(self, index):
                label = int(self.labels[index])
                return torch.full((3, 640), 1.0 + label), label

        layer = nn.Linear(640, 640)
        with torch.no_grad():
            layer.weight.zero_()
            layer.bias.zero_()
        model = QATModel(nn.Sequential(layer), 4, 8)
        model(torch.ones(1, 640))
        result = evaluate_validation(config(MODELS[2]), self.bundle(Clips()), model.eval())
        self.assertEqual(result["windows"], 24)
        self.assertEqual(result["reconstruction_agreement"], 1)
        self.assertEqual(result["ranking_agreement"], 1)
        self.assertEqual(result["integer_metric"], 1)
        self.assertEqual(result["absolute_metric_difference"], 0)

    def test_checkpoint_read_and_provenance(self):
        reference = config(MODELS[3])
        cfg = resolve_qat_config({**reference, "qat": {"weight_bits": 4, "activation_bits": 8}})
        x = torch.randn(2, *cfg["dataset"]["input_shape"])
        model = frozen_model(reference, x, 4, 8)
        bundle = self.bundle(TensorDataset(x, torch.tensor([0, 1])))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            save_checkpoint(path, {"config": cfg, "model": model.state_dict(), "run_id": "fixture",
                                   "state": {"epoch": 1}, "identity": {
                                       "seed": 0, "config_sha256": config_hash(cfg), "split_sha256": "split",
                                       "preprocess_sha256": "preprocess", "is_synthetic": False,
                                       "initial_fp32_sha256": "1" * 64,
                                   }})
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            recreated, identity = load_validation_checkpoint(path, digest, cfg, bundle)
            assert_nested_equal(self, model.state_dict(), recreated.state_dict())
            self.assertEqual(identity["qat_checkpoint_sha256"], digest)
            self.assertEqual(identity["initial_fp32_sha256"], "1" * 64)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_validation_checkpoint(path, "0" * 64, cfg, bundle)
            bundle.split_sha256 = "different"
            with self.assertRaisesRegex(ValueError, "dataset identity"):
                load_validation_checkpoint(path, digest, cfg, bundle)
