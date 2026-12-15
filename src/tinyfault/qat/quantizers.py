"""Deterministic fake quantizers and integer code construction for D1."""

import math

import torch
from torch import nn


WEIGHT_WIDTHS = (2, 4, 8)
ACTIVATION_RANGES = {4: (-8, 7), 8: (-128, 127), 16: (-32767, 32767)}
CLIPPING_CANDIDATES = 100
EMA_DECAY = 0.99


def _calculation(value):
    # Metal does not represent float64. Quantizer arithmetic still uses float64.
    device = "cpu" if value.device.type == "mps" else value.device
    return value.detach().to(device=device, dtype=torch.float64)


def round_half_away(value):
    magnitude = value.abs()
    lower = magnitude.floor()
    return torch.copysign(lower + (magnitude - lower >= 0.5), value)


def _codes(value, scale, zero_point, minimum, maximum):
    number = _calculation(value)
    scaled = number / scale.to(number)
    rounded = round_half_away(scaled) + zero_point.to(number)
    return rounded.clamp(minimum, maximum)


class _StraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, dequantized):
        return dequantized

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None


def _fake_quantize(value, codes, scale, zero_point):
    centered = (codes.to(torch.int32) - zero_point.to(device=codes.device)).to(value)
    return _StraightThrough.apply(value, centered * scale)


@torch.no_grad()
def search_weight_clipping(weight, bits):
    """Evaluate the 100 FP32 scales per channel with a fixed FP64 reduction."""
    if type(bits) is not int or bits not in WEIGHT_WIDTHS:
        raise ValueError("Weight widths must be 2, 4, or 8")
    rows = weight.detach().to(device="cpu", dtype=torch.float64).flatten(1)
    if not torch.isfinite(rows).all():
        raise ValueError("Weight clipping requires finite weights")
    qmax = (1 << (bits - 1)) - 1
    # Reverse the grid so argmin selects the largest threshold on an exact tie.
    grid = torch.arange(CLIPPING_CANDIDATES, 0, -1, dtype=torch.float64)
    scales = torch.ones(len(rows), dtype=torch.float32)
    indices = torch.full((len(rows),), CLIPPING_CANDIDATES, dtype=torch.int64)
    for channel, row in enumerate(rows):
        peak = row.abs().max()
        if peak == 0:
            continue
        thresholds = grid * peak / CLIPPING_CANDIDATES
        candidates = (thresholds / qmax).float()
        valid = candidates > 0
        if not valid.any():
            raise ValueError(f"Channel {channel} has no positive FP32 weight scale")
        denominator = candidates.double().unsqueeze(1)
        codes = round_half_away(row / denominator).clamp(-qmax, qmax)
        error = (row - denominator * codes).square()
        # Each cumulative sum visits weights in their original flattened order.
        mse = error.cumsum(dim=1)[:, -1] / row.numel()
        selected = mse.masked_fill(~valid, torch.inf).argmin()
        scales[channel] = candidates[selected]
        indices[channel] = grid[selected].long()
    return scales, indices


class WeightFakeQuantizer(nn.Module):
    def __init__(self, channels, bits):
        super().__init__()
        if type(bits) is not int or bits not in WEIGHT_WIDTHS:
            raise ValueError("Weight widths must be 2, 4, or 8")
        self.bits = bits
        self.qmax = (1 << (bits - 1)) - 1
        self.register_buffer("scale", torch.ones(channels, dtype=torch.float32))
        self.register_buffer("grid_index", torch.zeros(channels, dtype=torch.int64))

    def _broadcast_scale(self, weight):
        return self.scale.view(-1, *([1] * (weight.ndim - 1)))

    def encode(self, weight):
        scale = self._broadcast_scale(weight)
        zero = torch.zeros((), dtype=torch.int32, device=weight.device)
        return _codes(weight, scale, zero, -self.qmax, self.qmax).to(
            device=weight.device, dtype=torch.int8
        )

    def forward(self, weight):
        return _fake_quantize(
            weight, self.encode(weight), self._broadcast_scale(weight),
            torch.zeros((), dtype=torch.int32, device=weight.device),
        )


class ActivationFakeQuantizer(nn.Module):
    def __init__(self, bits):
        super().__init__()
        if type(bits) is not int or bits not in ACTIVATION_RANGES:
            raise ValueError("Activation widths must be 4, 8, or 16")
        self.bits = bits
        self.qmin, self.qmax = ACTIVATION_RANGES[bits]
        self.register_buffer("minimum", torch.zeros((), dtype=torch.float32))
        self.register_buffer("maximum", torch.zeros((), dtype=torch.float32))
        self.register_buffer("scale", torch.ones((), dtype=torch.float32))
        self.register_buffer("zero_point", torch.zeros((), dtype=torch.int32))
        self.register_buffer("updates", torch.zeros((), dtype=torch.int64))

    @torch.no_grad()
    def observe(self, value):
        lo, hi = (float(bound) for bound in torch.aminmax(value.detach()))
        if not math.isfinite(lo) or not math.isfinite(hi):
            raise ValueError("Activation observer requires finite extrema")
        if self.updates.item():
            lo = EMA_DECAY * float(self.minimum) + 0.01 * lo
            hi = EMA_DECAY * float(self.maximum) + 0.01 * hi
        # Round each updated extremum once to the stored FP32 format.
        extrema = torch.tensor([lo, hi], dtype=torch.float32)
        lo, hi = extrema.tolist()
        clipped_lo, clipped_hi = min(lo, 0.0), max(hi, 0.0)
        scale, zero = 1.0, 0
        if clipped_lo != clipped_hi:
            raw_scale = (
                max(abs(lo), abs(hi)) / self.qmax if self.bits == 16
                else (clipped_hi - clipped_lo) / (self.qmax - self.qmin)
            )
            scale = float(torch.tensor(raw_scale, dtype=torch.float32))
            if not (math.isfinite(scale) and scale > 0):
                raise ValueError("Activation observer produced an invalid FP32 scale")
            if self.bits != 16:
                candidate = torch.tensor(self.qmin - clipped_lo / scale, dtype=torch.float64)
                zero = int(round_half_away(candidate).clamp(self.qmin, self.qmax))
        self.minimum.fill_(lo)
        self.maximum.fill_(hi)
        self.scale.fill_(scale)
        self.zero_point.fill_(zero)
        self.updates.add_(1)

    def encode(self, value):
        dtype = torch.int16 if self.bits == 16 else torch.int8
        return _codes(value, self.scale, self.zero_point, self.qmin, self.qmax).to(
            device=value.device, dtype=dtype
        )

    def forward(self, value):
        if self.training:
            self.observe(value)
        elif not self.updates.item():
            raise ValueError("Activation observer must be initialized before evaluation")
        return _fake_quantize(value, self.encode(value), self.scale, self.zero_point)


def quantize_bias(folded_bias, input_scale, weight_scale):
    """Derive signed int32 bias codes without wrapping or saturating."""
    bias = _calculation(folded_bias)
    product = input_scale.to(bias) * weight_scale.to(bias)
    if not (torch.isfinite(product) & (product > 0)).all():
        raise ValueError("Bias quantization requires positive finite scales")
    rounded = round_half_away(bias / product)
    limits = torch.iinfo(torch.int32)
    if not ((rounded >= limits.min) & (rounded <= limits.max)).all():
        raise ValueError("Folded bias does not quantize to a signed int32 code")
    return rounded.to(device=folded_bias.device, dtype=torch.int32)


def dequantize_bias(codes, input_scale, weight_scale):
    # Convert the code to float64 before multiplication to retain all int32 bits.
    wide = _calculation(codes)
    return (wide * (input_scale.to(wide) * weight_scale.to(wide))).to(
        device=codes.device, dtype=torch.float32
    )
