"""Reuse D2's affine accumulator and apply one exact weight correction."""

from copy import copy

import torch

from ..integer.arithmetic import I32_MAX, I32_MIN, checked_add
from ..integer.operators import Domain


class _StorageRange(Domain):
    def centered_bounds(self):
        # A fault can cross the clean fused clamp and can set the A16 sign code.
        half = 1 << (self.bits - 1)
        return -half - self.zero, half - 1 - self.zero


def dot_safe(affine):
    view = copy(affine)
    dom = affine.domain
    view.domain = _StorageRange(dom.bits, dom.scale, dom.zero)
    low, high = view.accumulator_bounds()
    return bool(((low >= I32_MIN) & (high <= I32_MAX)).all())


class _Accumulator:
    @staticmethod
    def apply(value, site):
        return value

    store = apply


class CaptureAccumulator:
    """Capture D2's biased accumulator during an otherwise ordinary clean run."""

    def __init__(self, requant, capture):
        self.requant = requant
        self.capture = capture

    def apply(self, value, site):
        self.capture(value)
        return self.requant.apply(value, site)


def single_weight(clean, faulty, entry, value, site, *, faulty_dot_safe, clean_biased=None):
    """Use the shortcut only where both complete dot products are prefix-safe."""
    if not faulty_dot_safe or not dot_safe(clean):
        return faulty(value, site, faulty_dot_safe)
    channel, coefficient = divmod(entry, clean.weights.shape[1])
    delta = int(faulty.weights[channel, coefficient]) - int(clean.weights[channel, coefficient])
    if clean_biased is None:
        start = copy(clean)
        start.bias = torch.zeros_like(start.bias)
        start.requant = start.output = _Accumulator()
        acc = start(value, site, True).reshape(len(value), len(clean.weights), -1)
    else:
        # This inverts the successful D2 checked bias addition. The original
        # dot product was int32-safe, and the subtraction produces that value.
        acc = clean_biased - clean.bias.view(1, -1, 1)
    if clean.geometry is None:
        source = clean.domain.center(value[:, coefficient:coefficient + 1])
    else:
        # The D2 geometry gathers the coefficient at all output positions,
        # including SAME padding and the correct input group.
        patches = clean.geometry.patches(value, clean.domain.zero)
        group = channel // (len(clean.weights) // clean.groups)
        column = group * clean.weights.shape[1] + coefficient
        source = clean.domain.center(patches[..., column])
    # Both stored coefficients are W2/W4/W8 and input codes are at most A16.
    # The correction product is int32-safe independent of the data.
    acc[:, channel] = checked_add(acc[:, channel], source * delta, site, "single_weight_delta")
    acc = checked_add(acc, faulty.bias.view(1, -1, 1), site, "bias_add")
    return faulty.output.store(faulty.requant.apply(acc, site), site).reshape(len(value), *faulty.output_shape)
