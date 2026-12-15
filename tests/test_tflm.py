"""D3 export and protocol tests using deterministic CPU fixtures."""

import io
import json
import unittest
from types import SimpleNamespace

from common import ROOT, config
import numpy as np
import torch
from torch import nn

from tinyfault.integer import IntegerSimulator
from tinyfault.models import build_model
from tinyfault.models.reference import SameConv2d
from tinyfault.qat.model import QATModel
from tinyfault.tflm.export import ExportError, export_q1, schema
from tinyfault.tflm.parity import Comparison, HEADER, difference, fixed_point_words, read_frame
from tinyfault.tflm.selection import SELECTIONS, frozen_selection, median_validation_row, select_ids
from tinyfault.tflm.validation import selected_batches


CONFIGS = ("m1_resnet8.yaml", "m2_dscnn.yaml", "m3_autoencoder.yaml",
           "m4_har_cnn.yaml", "m5_mitbih_cnn.yaml")


def fixture(model, features, bits=8):
    qat = QATModel(model, bits, 8)
    with torch.no_grad():
        qat(features)
    return qat.eval(), IntegerSimulator(qat, features.shape[1:])


def load(payload):
    s, _ = schema()
    assert payload[4:8] == b"TFL3"
    return s.ModelT.InitFromObj(s.Model.GetRootAsModel(payload, 0))


class SelectionTests(unittest.TestCase):
    def test_five_frozen_fingerprints_and_exact_ids(self):
        for model, (_, expected_pool, expected_hash) in SELECTIONS.items():
            with self.subTest(model=model):
                original, selected, actual_hash = frozen_selection(ROOT, model)
                self.assertEqual(len(original), expected_pool)
                self.assertEqual(len(selected), 1000)
                self.assertEqual(actual_hash, expected_hash)
                self.assertEqual(select_ids(model, list(reversed(original))), selected)
                if model == "M2":
                    self.assertTrue(any(id_.startswith("silence/") for id_ in selected))
        with self.assertRaisesRegex(ValueError, "distinct"):
            select_ids("M1", ["x"] * 1000)
        with self.assertRaisesRegex(ValueError, "distinct"):
            select_ids("M1", [str(i) for i in range(999)])

    def test_median_uses_validation_performance(self):
        rows = [dict(seed=i, validation_metric=v, status="complete", is_synthetic=False,
                     environment_id="cpu", source_sha256="source") for i, v in enumerate((.7, .9, .6, .8, .5))]
        self.assertEqual(median_validation_row(rows)["seed"], 0)
        rows[4]["status"] = "paused"
        with self.assertRaisesRegex(ValueError, "completed"):
            median_validation_row(rows)

    def test_all_clip_windows_in_selected_order(self):
        ids = ["a", "b"]
        bundle = SimpleNamespace(
            datasets={"validation": [(torch.arange(5).view(5, 1), 1), (torch.arange(8, 11).view(3, 1), 0)]},
            manifest={"splits": {"validation": ids}, "details": {"clip_window_counts": {"a": 5, "b": 3}}},
        )
        batches = list(selected_batches(bundle, ids, ["b", "a"], "M3", 2))
        self.assertEqual([item for keys, _ in batches for item in keys],
                         [("b", i) for i in range(3)] + [("a", i) for i in range(5)])
        self.assertEqual(torch.cat([data for _, data in batches]).flatten().tolist(), [8, 9, 10, 0, 1, 2, 3, 4])


class ExportTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(0)

    def test_convolution_layout_per_channel_weights_bias_and_padding(self):
        conv = SameConv2d(2, 2, (1, 2), stride=(1, 2), bias=True)
        with torch.no_grad():
            conv.weight.copy_(torch.tensor([1, 2, 3, 4, -1, -2, 2, 3]).reshape_as(conv.weight))
            conv.bias.copy_(torch.tensor([0.125, -0.25]))
        _, sim = fixture(nn.Sequential(conv, nn.ReLU()), torch.randn(2, 2, 3, 5))
        payload, mapping = export_q1(sim, "fixture")
        model = load(payload)
        graph = model.subgraphs[0]
        node = graph.operators[0]
        layer = sim.steps[0].operation
        weights, bias = [graph.tensors[i] for i in node.inputs[1:]]
        s, _ = schema()
        self.assertEqual(node.builtinOptions.padding, s.Padding.SAME)
        self.assertEqual(node.builtinOptions.strideW, 2)
        self.assertEqual(node.builtinOptions.fusedActivationFunction, s.ActivationFunctionType.RELU)
        actual = model.buffers[weights.buffer].data.view(np.int8).reshape(weights.shape)
        expected = layer.weights.numpy().reshape(2, 2, 1, 2).transpose(0, 2, 3, 1)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(model.buffers[bias.buffer].data.view("<i4"), layer.bias.numpy())
        self.assertEqual(weights.quantization.quantizedDimension, 0)
        self.assertEqual(weights.quantization.scale.tolist(), sim._coefficients["0"][1])
        self.assertEqual(weights.quantization.zeroPoint.tolist(), [0, 0])
        self.assertEqual(graph.tensors[node.inputs[0]].quantization.zeroPoint.tolist(), [layer.domain.zero])
        np.testing.assert_array_equal(fixed_point_words(mapping["trace"][1]["fixed_point"]),
                                      layer.requant.multiplier.tolist() + layer.requant.shift.tolist())

    def test_depthwise_weights_permute_output_axis(self):
        conv = SameConv2d(2, 4, (1, 2), groups=2, bias=False)
        with torch.no_grad():
            conv.weight.copy_(torch.arange(8.0).reshape_as(conv.weight) - 3)
        _, sim = fixture(nn.Sequential(conv), torch.randn(2, 2, 3, 5))
        payload, meta = export_q1(sim, "fixture")
        model = load(payload)
        opcode = model.subgraphs[0].operators[0]
        weights = model.subgraphs[0].tensors[opcode.inputs[1]]
        self.assertEqual(meta["trace"][1]["operator"], "DEPTHWISE_CONV_2D")
        self.assertEqual(opcode.builtinOptions.depthMultiplier, 2)
        self.assertEqual(weights.shape.tolist(), [1, 1, 2, 4])
        self.assertEqual(weights.quantization.quantizedDimension, 3)
        packed = model.buffers[weights.buffer].data.view(np.int8).reshape(weights.shape)
        np.testing.assert_array_equal(packed[0, 0].T, sim.steps[0].operation.weights.numpy())

    def test_all_five_graphs_export_with_expected_operator_types(self):
        expected = [
            {"CONV_2D", "ADD", "AVERAGE_POOL_2D", "QUANTIZE", "RESHAPE", "FULLY_CONNECTED"},
            {"CONV_2D", "DEPTHWISE_CONV_2D", "AVERAGE_POOL_2D", "QUANTIZE", "RESHAPE", "FULLY_CONNECTED"},
            {"FULLY_CONNECTED"},
            {"CONV_2D", "AVERAGE_POOL_2D", "MAX_POOL_2D", "QUANTIZE", "RESHAPE", "FULLY_CONNECTED"},
            {"CONV_2D", "AVERAGE_POOL_2D", "MAX_POOL_2D", "QUANTIZE", "RESHAPE", "FULLY_CONNECTED"},
        ]
        for filename, allowed in zip(CONFIGS, expected, strict=True):
            with self.subTest(config=filename):
                cfg = config(filename)
                _, sim = fixture(build_model(cfg), torch.randn(2, *cfg["dataset"]["input_shape"]))
                payload, meta = export_q1(sim, cfg["model"]["id"])
                model = load(payload)
                trace = meta["trace"][1:-1]
                self.assertEqual({item["operator"] for item in trace} - {"QUANTIZE"}, allowed - {"QUANTIZE"})
                self.assertEqual(len(trace), len(model.subgraphs[0].operators))
                self.assertEqual(meta["trace"][-1]["tensor_index"], model.subgraphs[0].outputs[0])
                self.assertEqual([item["operator_index"] for item in trace], list(range(len(trace))))
                self.assertTrue(any(item["operator"] == "FULLY_CONNECTED" for item in trace))
        _, sim = fixture(nn.Sequential(nn.Linear(2, 2)), torch.randn(2, 2), bits=4)
        with self.assertRaisesRegex(ExportError, "W8"):
            export_q1(sim, "fixture")


def frame(op, tensor, data):
    array = np.asarray(data, dtype=np.int32 if tensor == -1 else np.int8)
    return HEADER.pack(op, tensor, array.ndim, array.nbytes) + np.asarray(array.shape, dtype="<i4").tobytes() + array.tobytes()


class TraceTests(unittest.TestCase):
    def test_framed_tensor_snapshots_survive_reuse(self):
        arena = np.zeros((1, 3), dtype=np.int8)
        arena[:] = [[1, 2, 3]]
        first = frame(0, 2, arena)
        arena[:] = [[-4, -5, -6]]
        stream = io.BytesIO(first + frame(1, 4, arena))
        self.assertEqual(read_frame(stream)[2].tolist(), [[1, 2, 3]])
        self.assertEqual(read_frame(stream)[2].tolist(), [[-4, -5, -6]])
        with self.assertRaisesRegex(ValueError, "Truncated"):
            read_frame(io.BytesIO(first[:-1]))

    def test_first_mismatch_reports_operator_and_exact_integer_codes(self):
        trace = [
            dict(layer="input", operator="INPUT", operator_index=-1, tensor_index=0, shape=[1, 2]),
            dict(layer="stem", operator="CONV_2D", operator_index=0, tensor_index=3, shape=[1, 2]),
            dict(layer="head", operator="FULLY_CONNECTED", operator_index=1, tensor_index=5, shape=[1, 2]),
            dict(layer="output", operator="OUTPUT", operator_index=-2, tensor_index=5, shape=[1, 2]),
        ]
        data = np.asarray([[1, 2]], dtype=np.int8)
        stream = io.BytesIO(b"".join(frame(p["operator_index"], p["tensor_index"], data + i)
                                     for i, p in enumerate(trace)))
        compare = Comparison(SimpleNamespace(steps=[]), {"model": "M1", "trace": trace}, [])
        compare._sample(stream, [data] * len(trace), 0, "validation/5")
        first = compare.first_mismatch
        self.assertEqual((first["model"], first["sample_id"], first["operator_index"], first["tensor_index"]),
                         ("M1", "validation/5", 0, 3))
        self.assertEqual(first["expected_codes"], [1, 2])
        self.assertEqual(first["actual_codes"], [2, 3])
        self.assertEqual(first["max_absolute_code_difference"], 1)
        self.assertEqual(first["differing_elements"], 2)
        mismatch = difference(trace[1], data, data.reshape(2, 1), "shape")
        self.assertEqual(mismatch["reason"], "tensor_shape")
