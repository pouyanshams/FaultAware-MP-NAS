"""Checked int32 arithmetic and TFLM double-rounding requantization."""

import math
from dataclasses import dataclass

import torch


I32_MIN = -(1 << 31)
I32_MAX = (1 << 31) - 1


class IntegerExecutionError(ValueError):
    def __init__(self, status, layer, operation, *, channel=None, sample=None, operands=None):
        self.status = status
        operands = {
            key: repr(value) if isinstance(value, float) and not math.isfinite(value) else value
            for key, value in (operands or {}).items()
        }
        self.diagnostic = dict(
            status=status, layer=layer, channel=channel, sample=sample,
            operation=operation, operands=operands,
        )
        super().__init__(str(self.diagnostic))


@dataclass(frozen=True)
class Site:
    layer: str
    samples: tuple = ()
    channel_axis: int = 1

    def require(self, valid, operation, **operands):
        valid = torch.as_tensor(valid, dtype=torch.bool)
        if bool(valid.all()):
            return
        index = tuple((~valid).nonzero()[0].tolist())
        values = {
            key: value.broadcast_to(valid.shape)[index].item()
            if isinstance(value, torch.Tensor) else value
            for key, value in operands.items()
        }
        raise IntegerExecutionError(
            "unsupported", self.layer, operation,
            channel=index[self.channel_axis] if len(index) > self.channel_axis else None,
            sample=self.samples[index[0]] if index and self.samples else None, operands=values,
        )


def _int32(*operands):
    if any(v.device.type != "cpu" or v.dtype != torch.int32 for v in operands):
        raise ValueError("Integer arithmetic requires CPU int32 operands")


def checked_add(a, b, site, operation):
    _int32(a, b)
    # The comparisons themselves are int32-safe, including b == INT32_MIN.
    upper = I32_MAX - b.clamp_min(0)
    lower = I32_MIN - b.clamp_max(0)
    site.require((a <= upper) & (a >= lower), operation, left=a, right=b)
    return a + b


def left_shift_bounds(exponent):
    return I32_MIN >> exponent, I32_MAX >> exponent


def checked_left_shift(value, exponent, site):
    _int32(value, exponent)
    site.require((exponent >= 0) & (exponent <= 30), "left_shift_count", shift=exponent)
    lower, upper = left_shift_bounds(exponent)
    site.require((value >= lower) & (value <= upper), "left_shift", value=value, shift=exponent)
    return value << exponent


def saturating_rounding_doubling_high_mul(a, b):
    _int32(a, b)
    # The fixed-point multiply has a defined wide intermediate; dot products
    # and bias additions stay int32.
    product = a.to(torch.int64) * b.to(torch.int64)
    nudge = torch.where(product >= 0, 1 << 30, 1 - (1 << 30))
    rounded = torch.div(product + nudge, 1 << 31, rounding_mode="trunc")
    return torch.where((a == I32_MIN) & (b == I32_MIN), I32_MAX, rounded).to(torch.int32)


def rounding_divide_by_pot(value, exponent, site=Site("requantization")):
    _int32(value, exponent)
    site.require((exponent >= 0) & (exponent <= 31), "right_shift_count", shift=exponent)
    mask = I32_MAX >> (31 - exponent)
    remainder = value & mask
    threshold = (mask >> 1) + (value < 0).to(torch.int32)
    return (value >> exponent) + (remainder > threshold).to(torch.int32)


def quantize_multiplier(real_multiplier):
    """Prepare a nonnegative real scale ratio as TFLM Q31 and a shift."""
    if not math.isfinite(real_multiplier) or real_multiplier < 0:
        raise ValueError("Invalid nonnegative requantization multiplier")
    if real_multiplier == 0:
        return 0, 0
    mantissa, shift = math.frexp(real_multiplier)
    scaled = mantissa * (1 << 31)
    lower = int(scaled)
    fixed = lower + int(scaled - lower >= 0.5)
    if fixed == 1 << 31:
        fixed >>= 1
        shift += 1
    if shift < -31:
        return 0, 0
    if shift > 30:
        raise ValueError(f"Unsupported requantization left shift {shift}")
    return fixed, shift


@dataclass(frozen=True)
class Requantization:
    multiplier: torch.Tensor
    shift: torch.Tensor

    @classmethod
    def prepare(cls, ratios, layer):
        parameters = []
        for channel, ratio in enumerate(ratios):
            try:
                parameters.append(quantize_multiplier(ratio))
            except ValueError as exc:
                raise IntegerExecutionError(
                    "unsupported", layer, "quantize_multiplier", channel=channel,
                    operands={"ratio": ratio, "reason": str(exc)},
                ) from exc
        multiplier, shift = zip(*parameters, strict=True)
        return cls(torch.tensor(multiplier, dtype=torch.int32), torch.tensor(shift, dtype=torch.int32))

    def apply(self, value, site):
        shape = (1, -1, *((1,) * (value.ndim - 2)))
        return multiply_by_quantized_multiplier(
            value, self.multiplier.view(shape), self.shift.view(shape), site,
        )


def multiply_by_quantized_multiplier(value, multiplier, shift, site=Site("requantization")):
    _int32(value, multiplier, shift)
    site.require(multiplier >= 0, "negative_multiplier", multiplier=multiplier)
    site.require((shift >= -31) & (shift <= 30), "multiplier_shift", shift=shift)
    shifted = checked_left_shift(value, shift.clamp_min(0), site)
    high = saturating_rounding_doubling_high_mul(shifted, multiplier)
    return rounding_divide_by_pot(high, (-shift).clamp_min(0), site)
