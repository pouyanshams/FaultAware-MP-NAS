"""D4 CPU tests. Statistical trials and sample identities are fixed below."""

import json
import math
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy.stats import binomtest, chisquare, t
from torch import nn

from test_integer import MODELS, config, fixed_affine, frozen_model
from tinyfault.datasets.toycar import clip_score
from tinyfault.faults import FaultLogError, FaultTrial, Scope, TensorSpec, Trial
from tinyfault.faults.masks import (
    Mask, WordMask, burst_coverage, burst_mask, burst_rate, independent_mask, single_flip,
)
from tinyfault.faults.rng import canonical_ber
from tinyfault.faults.shortcut import dot_safe, single_weight
from tinyfault.integer import IntegerSimulator
from tinyfault.integer.arithmetic import I32_MAX, I32_MIN, IntegerExecutionError, Site, checked_add
from tinyfault.integer.operators import Add, Affine, Domain, Pool
from tinyfault.models.reference import SameConv2d
from tinyfault.qat.model import QATModel


class MaskTests(unittest.TestCase):
    def test_frozen_rng_golden_decimal_aliases_and_unicode(self):
        a = Trial(0, 7, "FM1")
        digest = a.stream_digest("train/5", None, "single-flip").hex()
        self.assertEqual(digest, "8579ea2a2dd9298945a4d96ec429b51890522f06bee8a285d103fe51013895d5")
        self.assertEqual(int(a.generator("train/5", None, "single-flip").bit_generator.random_raw()),
                         0x34ECA8287ACC0EF5)
        self.assertNotEqual(a.digest, Trial(0, 8, "FM1").digest)
        self.assertNotEqual(a.stream_digest("é", None, "single-flip"),
                            a.stream_digest("e\u0301", None, "single-flip"))
        self.assertEqual(Trial(0, 7, "FM2", "1e-3").digest, Trial(0, 7, "FM2", "0.0010").digest)
        self.assertEqual(canonical_ber("-0.000"), "0")
        self.assertEqual(canonical_ber("0.0100"), "0.01")
        for bad in ("nan", "inf", "1.01", "-0.001", None, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Trial(0, 7, "FM2", bad)
        with self.assertRaisesRegex(ValueError, "null"):
            Trial(0, 7, "FM1", 0)

    def test_twos_complement_flip_and_stuck_all_widths(self):
        for width in (2, 4, 8, 16, 32):
            sign = 1 << (width - 1)
            dtype = torch.int32 if width == 32 else torch.int16 if width == 16 else torch.int8
            inputs = torch.tensor([-1, 0, -1, 0, 1, -sign], dtype=dtype)
            pattern = Mask((WordMask(0, 1), WordMask(1, 1, 1), WordMask(2, sign),
                            WordMask(3, sign, sign), WordMask(4, sign | 1, sign),
                            WordMask(5, sign | 1, 1)), stuck=True)
            expected = [-2, 1, sign-1, -sign, -sign, 1]
            self.assertEqual(pattern.apply(inputs, width).tolist(), expected)
            self.assertEqual(Mask((WordMask(0, sign), WordMask(1, sign))).apply(inputs, width).tolist(),
                             [sign - 1, -sign, -1, 0, 1, -sign])
            self.assertEqual(inputs.tolist(), [-1, 0, -1, 0, 1, -sign])
        # Low-bit signed minima and A16 -32768 are valid corruption patterns.

    def test_independent_draw_schedule_chunk_boundary_and_bit_filter(self):
        spec = TensorSpec("pointwise.0", "B", 0, (8210,), 32)
        trial = Trial(0, 7, "FM4", ".01")
        for bit in (None, 31):
            with self.subTest(bit=bit):
                actual = independent_mask(trial, "ignored", spec, bit)
                bits = np.arange(32) if bit is None else [bit]
                shape = spec.entries, len(bits)
                faulty = trial.generator(None, spec.key, "faulty").random(shape) < .01
                ones = trial.generator(None, spec.key, "stuck-value").random(shape) < .5
                expected = {}
                for row, col in np.argwhere(faulty):
                    f, v = expected.get(int(row), (0, 0))
                    pattern = 1 << int(bits[col])
                    expected[int(row)] = f | pattern, v | (pattern if ones[row, col] else 0)
                self.assertEqual(actual.words, tuple(WordMask(i, f, v) for i, (f, v) in expected.items()))

    def test_independent_ber_and_stuck_value_statistics(self):
        # Predeclared trials [0, 7, mode, "0.001"], same statistical tensor
        # name and one transient sample "train/5". No seed retries.
        records = []
        for mode, role in (("FM2", "A"), ("FM3", "W"), ("FM4", "B"), ("FM5", "A")):
            bits = 1_600_000
            width = 32 if mode == "FM4" else 8
            trial = Trial(0, 7, mode, "1e-3")
            spec = TensorSpec("ber.audit", role, 0, (bits // width,), width)
            mask = independent_mask(trial, "train/5", spec)
            observed = mask.affected_bits
            probability = binomtest(observed, bits, .001).pvalue
            row = dict(mode=mode, eligible_bits=bits, affected_bits=observed, expected_ber=.001,
                       measured_ber=observed/bits, binomial_p=probability)
            self.assertGreater(probability, .01, row)
            if mask.stuck:
                ones = sum(word.ones.bit_count() for word in mask.words)
                row.update(stuck_ones=ones, stuck_zeros=observed-ones,
                           stuck_balance_p=binomtest(ones, observed, .5).pvalue)
                self.assertGreater(row["stuck_balance_p"], .01, row)
            records.append(row)
        print("D4 independent statistical receipts " + json.dumps(records))

    def test_fm1_uniform_entry_then_bit_and_fixed_bit_scope(self):
        specs = (TensorSpec("first", "A", 0, (3,), 4), TensorSpec("second", "A", 0, (2,), 8))
        trial = Trial(0, 7, "FM1")
        scope = Scope()
        counts = np.zeros(5, dtype=np.int64)
        position = [np.zeros(4, dtype=np.int64), np.zeros(8, dtype=np.int64)]
        for i in range(5000):
            spec, mask = single_flip(trial, f"fm1/uniform/{i}", scope, specs)
            self.assertEqual(mask.affected_bits, 1)
            index = specs.index(spec)
            counts[(0, 3)[index] + mask.words[0].entry] += 1
            position[index][mask.words[0].affected.bit_length()-1] += 1
        tests = [chisquare(v).pvalue for v in (counts, *position)]
        self.assertTrue(all(p > .01 for p in tests), (counts, position, tests))
        print("D4 FM1 uniformity " + json.dumps(
            dict(entries=counts.tolist(), positions=[x.tolist() for x in position], p_values=tests)))
        for i in range(32):
            fixed = Scope(bit=7)
            spec, mask = single_flip(trial, f"fm1/fixed/{i}", fixed, fixed.select(trial, specs))
            self.assertEqual(spec, specs[1])
            self.assertEqual(mask.words[0].affected, 128)
        with self.assertRaisesRegex(ValueError, "Empty eligible"):
            Scope(bit=8).select(trial, specs)
        with self.assertRaisesRegex(ValueError, "Empty eligible"):
            Scope(layer="missing").select(trial, specs)
        with self.assertRaisesRegex(ValueError, "Invalid tensor kind"):
            Scope(kinds=("W",)).select(Trial(0, 0, "FM2", 0), specs)
        with self.assertRaisesRegex(ValueError, "single-bit"):
            Scope(bit=0).select(Trial(0, 0, "FM2b", 0), specs)

    def test_burst_golden_rate_and_or_overlap(self):
        self.assertEqual(burst_coverage(4), (11/18, 8/9, 8/9, 11/18))
        for width in (4, 8, 16):
            for p in (.001, .2, .99):
                h = burst_coverage(width)
                u = burst_rate(17, width, p) / 17
                self.assertAlmostEqual(sum(-math.expm1(-u * value) for value in h) / width, p, 14)
        spec = TensorSpec("burst", "A", 0, (2,), 4)
        trial = Trial(0, 7, "FM2b", 0)
        self.assertEqual(burst_mask(trial, "id", spec), Mask())
        with self.assertRaisesRegex(ValueError, "finite Poisson"):
            Trial(0, 7, "FM2b", 1)
        # The generator's successive integers are length, word, start.
        draws = iter((2, 0, 0, 3, 0, 1, 2, 1, 2))
        fake = SimpleNamespace(poisson=lambda _: 3, integers=lambda *_: next(draws))
        with patch.object(Trial, "generator", return_value=fake):
            mask = burst_mask(Trial(0, 7, "FM2b", ".1"), "id", spec)
        self.assertEqual(mask.words, (WordMask(0, 15), WordMask(1, 12)))
        self.assertEqual(mask.length_counts, (2, 1, 0))
        self.assertEqual(mask.affected_bits, 6)
        self.assertEqual(mask.apply(torch.tensor([0, 0], dtype=torch.int8), 4).tolist(), [-1, -4])

    def test_burst_correlated_distinct_rate_and_lengths(self):
        spec = TensorSpec("burst.audit", "A", 0, (32,), 4)
        trial = Trial(0, 7, "FM2b", ".025")
        counts = np.zeros(3, dtype=np.int64)
        by_start = {length: np.zeros(spec.width - length + 1, dtype=np.int64) for length in (2, 3, 4)}
        rates = []

        def on_burst(entry, start, length):
            self.assertIn(entry, range(spec.entries))
            self.assertIn(start, range(spec.width - length + 1))
            by_start[length][start] += 1

        for i in range(4096):
            mask = burst_mask(trial, f"burst/{i}", spec, on_burst)
            self.assertEqual(sum(mask.length_counts), mask.attempted_bursts)
            self.assertTrue(all(word.affected < 1 << spec.width for word in mask.words))
            counts += mask.length_counts
            rates.append(mask.affected_bits / (spec.entries * spec.width))
        # Each independently keyed mask is a replicate. Bits within a mask are correlated.
        mean = float(np.mean(rates))
        half = float(t.ppf(.995, len(rates)-1) * np.std(rates, ddof=1) / np.sqrt(len(rates)))
        self.assertLess(abs(mean - trial.probability), half)
        self.assertGreater(chisquare(counts).pvalue, .01)
        starts_p = {n: float(chisquare(v).pvalue) for n, v in by_start.items() if len(v) > 1}
        self.assertTrue(all(p > .01 for p in starts_p.values()), starts_p)
        print("D4 burst statistical receipt " + json.dumps(
            dict(replicates=len(rates), eligible_bits_per_mask=128, mean_ber=mean, interval_99=[mean-half, mean+half],
                 expected_ber=.025, lengths=counts.tolist(), lengths_p=chisquare(counts).pvalue,
                 start_p=starts_p, lambda_per_mask=burst_rate(32, 4, .025))))


def _affine(layer, shape, weights, bits=8, domain=Domain(8, .25, -5)):
    aff = fixed_affine(layer, weights, [0] * layer.weight.shape[0], [.125] * layer.weight.shape[0], bits)
    return Affine(aff, domain, Domain(8, .25, 0), shape, "affine")


class ShortcutTests(unittest.TestCase):
    def test_exact_dense_spatial_depthwise_grouped_and_temporal(self):
        rng = torch.Generator().manual_seed(0)
        cases = [
            (nn.Linear(6, 3, bias=False), (6,)),
            (SameConv2d(2, 3, (2, 3), stride=(2, 1), dilation=(1, 2), bias=False), (2, 5, 7)),
            (SameConv2d(3, 6, (1, 3), groups=3, bias=False), (3, 4, 5)),
            (nn.Conv1d(4, 4, 3, padding=2, dilation=2, groups=2, bias=False), (4, 7)),
        ]
        for layer, shape in cases:
            for bits in (2, 4, 8):
                with self.subTest(layer=layer, bits=bits):
                    top = (1 << (bits - 1)) - 1
                    weights = torch.randint(-top, top + 1, layer.weight.shape, generator=rng).tolist()
                    clean = _affine(layer, shape, weights, bits)
                    codes = torch.randint(-64, 50, (3, *shape), dtype=torch.int8, generator=rng)
                    with patch("tinyfault.faults.shortcut.checked_add", wraps=checked_add) as add:
                        for index in range(clean.weights.numel()):
                            faulty = copy(clean)
                            faulty.weights = Mask((WordMask(index, 1 << (bits - 1)),)).apply(clean.weights, bits)
                            expected = faulty(codes, Site("affine"), False)
                            observed = single_weight(clean, faulty, index, codes, Site("affine"),
                                                     faulty_dot_safe=dot_safe(faulty))
                            self.assertTrue(torch.equal(observed, expected))
                        self.assertTrue(any(call.args[3] == "single_weight_delta" for call in add.call_args_list))

    def test_int32_boundary_and_uncertified_fallback(self):
        value = torch.tensor([[1]], dtype=torch.int8)
        clean = _affine(nn.Linear(1, 1, bias=False), (1,), [[0]], domain=Domain(8, .25, 0))
        for bound, weight in ((I32_MAX, 1), (I32_MIN, -1)):
            faulty = copy(clean)
            faulty.weights, faulty.bias = torch.tensor([[weight]], dtype=torch.int32), torch.tensor([bound], dtype=torch.int32)
            with self.assertRaises(IntegerExecutionError) as full:
                faulty(value, Site("affine", ("x",)), False)
            with self.assertRaises(IntegerExecutionError) as shortcut:
                single_weight(clean, faulty, 0, value, Site("affine", ("x",)), faulty_dot_safe=dot_safe(faulty))
            self.assertEqual(shortcut.exception.diagnostic, full.exception.diagnostic)
            faulty.bias -= weight
            self.assertTrue(torch.equal(faulty(value, Site("affine"), False), single_weight(
                clean, faulty, 0, value, Site("affine"), faulty_dot_safe=dot_safe(faulty))))

        # A16 full storage bounds can exceed int32 even with individually valid products.
        # An uncertifiable correction must preserve the first checked D2 prefix failure.
        n = 520
        clean = _affine(nn.Linear(n, 1, bias=False), (n,), [[127] * n], domain=Domain(16, .25, 0))
        faulty = copy(clean)
        faulty.weights = clean.weights.clone()
        faulty.weights[0, 0] = -1
        self.assertFalse(dot_safe(faulty))
        inputs = torch.full((1, n), 32767, dtype=torch.int16)
        with self.assertRaises(IntegerExecutionError) as full:
            faulty(inputs, Site("affine", ("x",)), False)
        with patch("tinyfault.faults.shortcut._Accumulator", side_effect=AssertionError("shortcut ran")):
            with self.assertRaises(IntegerExecutionError) as safe:
                single_weight(clean, faulty, 0, inputs, Site("affine", ("x",)), faulty_dot_safe=False)
        self.assertEqual(safe.exception.diagnostic, full.exception.diagnostic)


class GraphFaultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(144)
        cls.simulators = {}
        for path in MODELS:
            cfg = config(path)
            model = cfg["model"]["id"]
            shape = tuple(cfg["dataset"]["input_shape"])
            x = torch.randn(2, *shape)
            sim = IntegerSimulator(frozen_model(cfg, x, 8, 8), shape)
            cls.simulators[model] = sim, x

    def fault(self, model, sim, mode, ber=None, scope=Scope()):
        return FaultTrial(sim, model, sim.quantization_sha256, Trial(0, 7, mode, ber), scope)

    def test_all_modes_all_architectures_and_exact_zero_identity(self):
        for model, (sim, features) in self.simulators.items():
            codes = sim.encode_input(features)
            samples = [("toy", 0), ("toy", 1)] if model == "M3" else ["a", "b"]
            clean = sim.run(codes)
            for mode in ("FM1", "FM2", "FM2b", "FM3", "FM4", "FM5"):
                with self.subTest(model=model, mode=mode):
                    scope = Scope(kinds=("W",)) if mode in ("FM3", "FM4") else Scope()
                    if mode != "FM1":
                        zero = self.fault(model, sim, mode, 0, scope)
                        self.assertTrue(torch.equal(zero.run(codes, samples), clean))
                        self.assertTrue(torch.equal(zero.run(codes, samples, log=lambda _: None), clean))
                    faults = self.fault(model, sim, mode, None if mode == "FM1" else ".01", scope)
                    events = []
                    self.assertTrue(torch.equal(faults.run(codes, samples, enabled=False, log=events.append), clean))
                    self.assertEqual(events, [])
                    output = faults.run(codes, samples, log=events.append)
                    self.assertEqual(output.shape, clean.shape)
                    injections = [row for row in events if row["record_type"] == "injection"]
                    self.assertTrue(injections)
                    expected_kind = "W" if mode in ("FM3", "FM4") else "A"
                    self.assertEqual({row["tensor_kind"] for row in injections}, {expected_kind})
                    if mode == "FM1":
                        self.assertEqual(len(injections), len(samples))
                    if mode == "FM2b":
                        summaries = [e for e in events if e["record_type"] == "burst_summary"]
                        attempts = [e for e in events if e["record_type"] == "burst"]
                        self.assertEqual(len(attempts), sum(e["attempted_bursts"] for e in summaries))
                        self.assertEqual(len(injections), sum(e["distinct_flipped_bits"] for e in summaries))
                    self.assertTrue(torch.equal(sim.run(codes), clean))
                    if model != "M3":
                        self.assertEqual(len([e for e in events if e["record_type"] == "decision"]), len(samples))

    def test_inventory_alias_exclusion_and_stable_cross_profile_ids(self):
        sim, _ = self.simulators["M1"]
        plan = self.fault("M1", sim, "FM1")
        activations = [t for t in plan.tensors if t.role == "A"]
        self.assertEqual([a.layer for a in activations], [step.name for step in sim.steps if step.operation])
        self.assertNotIn(sim.input_slot, [a.layer for a in activations])
        self.assertEqual(next(a for a in activations if a.layer == sim.steps[-1].name).shape,
                         sim.output_edge.shape)
        self.assertTrue(all(a.entries == math.prod(a.shape) for a in activations))
        residual = next(step for step in sim.steps if isinstance(step.operation, Add))
        self.assertEqual({x.key for x in plan.tensors if x.layer == residual.name and x.role == "Q_SHIFT"},
                         {(residual.name, "Q_SHIFT", slot) for slot in range(3)})
        cfg = config(MODELS[0])
        shape = cfg["dataset"]["input_shape"]
        q2 = IntegerSimulator(frozen_model(cfg, torch.randn(2, *shape), 4, 8), shape)
        self.assertEqual([x.key for x in plan.tensors], [x.key for x in self.fault("M1", q2, "FM1").tensors])

    def test_activation_injected_after_clamp_and_read_by_each_consumer(self):
        for model, (sim, features) in self.simulators.items():
            codes = sim.encode_input(features[:1])
            clean = {}
            sim.run(codes, capture=clean)
            by_slot = {step.edge.slot: step for step in sim.steps}
            if model == "M1":
                add = next(step for step in sim.steps if isinstance(step.operation, Add))
                branch = next(by_slot[slot] for slot in add.inputs if not by_slot[slot].edge.domain.relu)
                pairs = [(branch, add), (add, next(s for s in sim.steps if add.edge.slot in s.inputs))]
                self.assertFalse(branch.edge.domain.relu)
                self.assertTrue(add.edge.domain.relu)
            elif model == "M2":
                depthwise = next(s for s in sim.steps if isinstance(s.operation, Affine) and s.operation.groups > 1)
                pointwise = next(s for s in sim.steps if depthwise.edge.slot in s.inputs)
                pairs = [(depthwise, pointwise), (pointwise, next(s for s in sim.steps if pointwise.edge.slot in s.inputs))]
            elif model == "M3":
                pairs = [(sim.steps[0], sim.steps[1]), (sim.steps[-2], sim.steps[-1]), (sim.steps[-1], None)]
            else:
                pool = next(s for s in sim.steps if isinstance(s.operation, Pool) and not s.operation.average)
                pairs = [(by_slot[pool.inputs[0]], pool), (pool, next(s for s in sim.steps if pool.edge.slot in s.inputs))]
            for producer, consumer in pairs:
                with self.subTest(model=model, producer=producer.name):
                    sample = ("clip", 0) if model == "M3" else "item"
                    activations = self.fault(model, sim, "FM1", scope=Scope(layer=producer.name, bit=7))
                    events, seen = [], []
                    if consumer is None:
                        output = activations.run(codes, [sample], log=events.append)
                    else:
                        cls = type(consumer.operation)
                        invoke = cls.__call__

                        def spy(operation, value, site, certified):
                            if site.layer == consumer.name:
                                inputs = value if isinstance(operation, Add) else (value,)
                                seen.append(inputs[consumer.inputs.index(producer.edge.slot)].clone())
                            return invoke(operation, value, site, certified)

                        with patch.object(cls, "__call__", spy):
                            output = activations.run(codes, [sample], log=events.append)
                    event = next(e for e in events if e["record_type"] == "injection")
                    expected = clean[producer.edge.slot].clone().contiguous()
                    flat = expected.view(-1)
                    index = event["entry_index"]
                    self.assertEqual(event["clean_code"], int(flat[index]))
                    if producer.edge.domain.relu:
                        self.assertGreaterEqual(event["clean_code"], producer.edge.domain.zero)
                    flipped = (event["clean_code"] & 255) ^ 128
                    flat[index] = flipped - 256 if flipped >= 128 else flipped
                    self.assertEqual(int(flat[index]), event["faulty_code"])
                    self.assertTrue(torch.equal(seen[-1] if seen else output, expected))

    def test_execution_order_rebatching_and_persistent_masks(self):
        sim, features = self.simulators["M4"]
        codes = sim.encode_input(features)

        def traced(plan, inputs, ids):
            events = []
            result = plan.run(inputs, ids, log=events.append)
            injections = {(e["sample_id"], e["tensor_id"], e["entry_index"], e["bit_position"],
                           e["clean_code"], e["faulty_code"]) for e in events if e["record_type"] == "injection"}
            return result, injections

        for mode in ("FM1", "FM2", "FM2b", "FM3", "FM4", "FM5"):
            with self.subTest(mode=mode):
                scope = Scope(kinds=("W",)) if mode in ("FM3", "FM4") else Scope()
                plan = self.fault("M4", sim, mode, None if mode == "FM1" else ".005", scope)
                with patch("tinyfault.faults.execution.independent_mask", wraps=independent_mask) as generator:
                    reference, original_masks = traced(plan, codes, ["first", "second"])
                    actual, reordered_masks = traced(plan, codes.flip(0), ["second", "first"])
                    self.assertTrue(torch.equal(actual.flip(0), reference))
                    self.assertEqual(original_masks, reordered_masks)
                    with ThreadPoolExecutor(2) as workers:
                        out = list(workers.map(lambda i: traced(plan, codes[i:i+1], ("first", "second")[i:i+1]), (1, 0)))
                    self.assertTrue(torch.equal(torch.cat([row[0] for row in out[::-1]]), reference))
                    self.assertEqual(original_masks, out[0][1] | out[1][1])
                    if mode in ("FM3", "FM4", "FM5"):
                        self.assertEqual(generator.call_count, 0)
        spec = TensorSpec("activation", "A", 0, (2000,), 8)
        trial = Trial(0, 7, "FM2", ".01")
        self.assertNotEqual(independent_mask(trial, "a", spec), independent_mask(trial, "b", spec))
        self.assertNotEqual(independent_mask(trial, "a", spec),
                            independent_mask(Trial(0, 8, "FM2", ".01"), "a", spec))

    def test_parameter_faults_restore_after_success_and_exceptions(self):
        sim, features = self.simulators["M5"]
        codes = sim.encode_input(features[:1])
        before = sim.run(codes)
        first = sim.steps[0].name
        for mode in ("FM3", "FM4"):
            for kind in ("W", "B"):
                with self.subTest(mode=mode, kind=kind):
                    trial = self.fault("M5", sim, mode, 1, Scope(layer=first, kinds=(kind,), bit=0))
                    records = []
                    trial.run(codes, ["a"], log=records.append)
                    self.assertTrue(any(e.get("tensor_kind") == kind for e in records))
                    self.assertTrue(torch.equal(before, sim.run(codes)))
            trial = self.fault("M5", sim, mode, 1, Scope(layer=first, kinds=("Q_MULT",), bit=31))
            records = []
            if mode == "FM4":
                self.assertTrue(any(w.ones for mask in trial._persistent.values() for w in mask.words))
            with self.assertRaisesRegex(IntegerExecutionError, "negative_multiplier"):
                trial.run(codes, ["a"], log=records.append)
            self.assertEqual(records[-1]["record_type"], "execution_error")
            self.assertTrue(torch.equal(before, sim.run(codes)))
        for mode, scope in (("FM3", Scope(kinds=("W",))), ("FM4", Scope(kinds=("W",))), ("FM5", Scope())):
            trial = self.fault("M5", sim, mode, 1, scope)

            def fail_on_injection(row):
                if row["record_type"] == "injection":
                    raise RuntimeError("test interrupted")

            with self.assertRaisesRegex(FaultLogError, "test interrupted") as error:
                trial.run(codes, ["a"], log=fail_on_injection)
            self.assertIsInstance(error.exception.__cause__, RuntimeError)
            self.assertTrue(torch.equal(before, sim.run(codes)))
        # D2 checks malformed shift codes as received.
        shift = self.fault("M5", sim, "FM3", 1, Scope(layer=first, kinds=("Q_SHIFT",), bit=30))
        with self.assertRaisesRegex(IntegerExecutionError, "multiplier_shift"):
            shift.run(codes, ["a"])
        self.assertTrue(torch.equal(before, sim.run(codes)))

    def test_low_width_profiles_preserve_corrupted_storage_extrema(self):
        x = torch.tensor([[1., -1.], [-2., 2.]])
        for weight, activation in ((2, 4), (4, 8), (8, 16)):
            with self.subTest(weight=weight, activation=activation):
                qat = QATModel(nn.Sequential(nn.Linear(2, 2, bias=False), nn.ReLU()), weight, activation)
                with torch.no_grad():
                    qat(x)
                sim = IntegerSimulator(qat.eval(), (2,))
                encoded = sim.encode_input(x)
                clean = sim.run(encoded)
                facts = self.fault("M4", sim, "FM2", 1, Scope(bit=activation - 1))
                expected = (clean.to(torch.int32) ^ (1 << (activation-1))) & ((1 << activation)-1)
                expected = torch.where(expected >= 1 << (activation-1), expected - (1 << activation), expected)
                self.assertEqual(facts.run(encoded, ["low", "high"]).tolist(), expected.tolist())
                self.assertTrue(torch.equal(sim.run(encoded), clean))

    def test_fm1_parameter_shortcut_and_multiweight_exclusion(self):
        sim, features = self.simulators["M4"]
        codes = sim.encode_input(features)
        first = sim.steps[0].name
        records = []
        plan = self.fault("M4", sim, "FM1", scope=Scope(layer=first, kinds=("W",), bit=7))
        with patch("tinyfault.faults.shortcut._Accumulator", side_effect=AssertionError("clean dot was repeated")):
            self.assertTrue(torch.equal(plan.run(codes, ["one", "two"], log=records.append),
                                        plan.run(codes, ["one", "two"], use_shortcut=False)))
        self.assertEqual(len([r for r in records if r["record_type"] == "injection"]), 2)
        with patch("tinyfault.faults.execution.single_weight", side_effect=AssertionError("shortcut ran")):
            self.fault("M4", sim, "FM3", 1, Scope(layer=first, kinds=("W",), bit=0)).run(codes, ["one", "two"])

    def test_m3_clip_score_and_replay_records(self):
        sim, features = self.simulators["M3"]
        trial = self.fault("M3", sim, "FM1")
        events = []
        a = trial.score_clip(features, "clip-é", batch_size=1, log=events.append)
        b = trial.score_clip(features, "clip-é", batch_size=2)
        self.assertEqual(a, b)
        domain = sim.output_domain
        output = sim.run(sim.encode_input(features))
        self.assertEqual(a["clean_score"], clip_score(features.numpy(),
                         ((output.to(torch.int32) - domain.zero).float() * domain.scale).numpy()))
        self.assertEqual(a["score_change"], a["faulty_score"] - a["clean_score"])
        self.assertEqual(events[-1]["sample_id"], "clip-é")
        self.assertEqual(events[-1]["record_type"], "clip_score")
        self.assertEqual(events[0]["sample_id"], ("clip-é", 0))
        json.dumps(events, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
