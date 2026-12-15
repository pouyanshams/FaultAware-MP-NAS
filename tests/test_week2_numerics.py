"""Archived M1 and M4 boundary witnesses, expressed as small CPU golden tests."""
import unittest

import torch
from torch import nn

from tinyfault.integer.arithmetic import (
    IntegerExecutionError, Requantization, Site, multiply_by_quantized_multiplier,
    quantize_multiplier, saturating_rounding_doubling_high_mul,
)
from tinyfault.integer.operators import Domain, Pool


class Week2Numerics(unittest.TestCase):
    def test_m1_rejects_shift_56_at_reported_channel(self):
        with self.assertRaises(IntegerExecutionError) as caught:
            Requantization.prepare([1., 3.74567077803864e16], "stacks.0.first.0")
        diagnostic = caught.exception.diagnostic
        self.assertEqual(diagnostic["channel"], 1)
        self.assertEqual(diagnostic["operation"], "quantize_multiplier")
        self.assertIn("left shift 56", diagnostic["operands"]["reason"])
        self.assertEqual(quantize_multiplier(2.**29)[1], 30)
        with self.assertRaisesRegex(ValueError, "left shift 31"):
            quantize_multiplier(2.**30)

    def test_m4_first_conv_double_rounding(self):
        # Original HAR validation indices 711, 719 and 1320.
        acc = torch.tensor([348, 1372, 1826], dtype=torch.int32)
        mul = torch.tensor([1181927897, 1101871026, 1241469254], dtype=torch.int32)
        shift = torch.tensor([-7, -7, -6], dtype=torch.int32)
        high = saturating_rounding_doubling_high_mul(acc, mul)
        self.assertEqual(high.tolist(), [192, 704, 1056])
        out = multiply_by_quantized_multiplier(acc, mul, shift)
        self.assertEqual((out - 128).tolist(), [-126, -122, -111])
        once = (acc.double() * mul / 2.**(31 - shift.double()) + .5).floor()
        self.assertEqual((once - 128).tolist(), [-127, -123, -112])

    def test_signed_mean_ties_precede_zero_point_and_rescaling(self):
        domain = Domain(8, .25, -5)
        target = Domain(8, .125, 3)
        layer = Pool(nn.AdaptiveAvgPool1d(1), domain, target, (4, 32), "6", average=True)
        codes = torch.tensor([-128, -1, 0, 127], dtype=torch.int8).view(1, 4, 1).repeat(1, 1, 32)
        codes[:, 1:3, 16:] += 1
        # Stored means -128, -0.5, 0.5, 127 round to -128, -1, 1, 127.
        for certified in (False, True):
            out = layer(codes, Site("6"), certified)
            self.assertEqual(out.flatten().tolist(), [-128, 11, 15, 127])
