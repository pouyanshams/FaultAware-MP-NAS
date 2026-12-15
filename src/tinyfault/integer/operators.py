"""Integer operators for the frozen reference network graph."""

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from ..models.reference import SameConv2d
from ..qat.quantizers import ACTIVATION_RANGES, quantize_bias
from .arithmetic import (
    I32_MAX, I32_MIN, IntegerExecutionError, Requantization, Site, checked_add,
    checked_left_shift,
)


def _int(value):
    return torch.tensor(value, dtype=torch.int32)


@dataclass(frozen=True)
class Domain:
    bits: int
    scale: float
    zero: int
    relu: bool = False

    def __post_init__(self):
        if (self.bits not in ACTIVATION_RANGES or not math.isfinite(self.scale) or self.scale <= 0
                or self.zero not in range(self.minimum, self.maximum + 1)
                or (self.bits == 16 and self.zero != 0)):
            raise ValueError("Invalid frozen activation quantization parameters")

    @property
    def minimum(self):
        return ACTIVATION_RANGES[self.bits][0]

    @property
    def maximum(self):
        return ACTIVATION_RANGES[self.bits][1]

    @property
    def lower(self):
        return self.zero if self.relu else self.minimum

    @property
    def dtype(self):
        return torch.int16 if self.bits == 16 else torch.int8

    def center(self, value):
        return value.to(torch.int32) - self.zero

    def store(self, value, site):
        shifted = checked_add(value, _int(self.zero), site, "output_zero_point")
        return shifted.clamp(self.lower, self.maximum).to(self.dtype)

    def centered_bounds(self):
        return self.lower - self.zero, self.maximum - self.zero


def _check_bounds(lo, hi, site, operation):
    site.require((lo >= I32_MIN) & (hi <= I32_MAX), operation, lower=lo, upper=hi)


def _requant_bounds(lo, hi, parameters, site):
    """Propagate a monotonic nonnegative requantizer over certified endpoints."""
    endpoints = torch.stack((lo, hi)).to(torch.int32)
    values = parameters.apply(endpoints, site).to(torch.int64)
    return values[0], values[1]


def _check_store(lo, hi, output, site):
    _check_bounds(lo + output.zero, hi + output.zero, site, "output_zero_point_bound")


@dataclass(frozen=True)
class Geometry:
    spatial: tuple
    kernel: tuple
    stride: tuple
    dilation: tuple
    pads: tuple
    output: tuple

    @classmethod
    def convolution(cls, layer, spatial):
        kernel, stride, dilation = layer.kernel_size, layer.stride, layer.dilation
        effective = tuple(1 + d * (k - 1) for d, k in zip(dilation, kernel, strict=True))
        if isinstance(layer, SameConv2d):
            out = tuple((n + s - 1) // s for n, s in zip(spatial, stride, strict=True))
            total = tuple(
                max((o - 1) * s + k - n, 0)
                for o, n, s, k in zip(out, spatial, stride, effective, strict=True)
            )
            pads = tuple((p // 2, p - p // 2) for p in total)
        else:
            pads = tuple((p, p) for p in layer.padding)
            out = tuple(
                (n + l + r - k) // s + 1
                for n, (l, r), k, s in zip(spatial, pads, effective, stride, strict=True)
            )
        if min(out) <= 0:
            raise ValueError("Convolution has no output positions")
        return cls(spatial, kernel, stride, dilation, pads, out)

    def patches(self, value, zero):
        pad = tuple(p for pair in reversed(self.pads) for p in pair)
        padded = F.pad(value, pad, value=zero).contiguous()
        steps = padded.stride()[2:]
        positions = tuple(s * d for s, d in zip(steps, self.stride, strict=True))
        kernel = tuple(s * d for s, d in zip(steps, self.dilation, strict=True))
        windows = padded.as_strided(
            (*padded.shape[:2], *self.output, *self.kernel),
            (*padded.stride()[:2], *positions, *kernel),
        )
        dims = len(self.output)
        return windows.permute(0, *range(2, 2 + dims), 1, *range(2 + dims, 2 + 2 * dims)).reshape(
            len(value), math.prod(self.output), -1,
        )


class Affine:
    def __init__(self, qat, domain, output, input_shape, name):
        self.domain, self.output, self.name = domain, output, name
        layer = qat.affine
        scale = qat.weight_quantizer.scale
        parameters = Site(name, channel_axis=0)
        parameters.require(torch.isfinite(scale) & (scale > 0), "weight_scale", scale=scale)
        parameters.require(torch.isfinite(layer.weight).flatten(1).all(1), "weight_codes",
                           reason="nonfinite weights")
        self.weights = qat.weight_quantizer.encode(layer.weight).flatten(1).to(torch.int32)
        input_scale = torch.tensor(domain.scale, dtype=torch.float32)
        try:
            self.bias = qat.bias_codes(input_scale)
        except ValueError:
            # Use the same D1 conversion to locate the failing channel.
            for channel, (bias, weight_scale) in enumerate(zip(layer.bias, scale, strict=True)):
                try:
                    quantize_bias(bias, input_scale, weight_scale)
                except ValueError as exc:
                    raise IntegerExecutionError(
                        "unsupported", name, "bias_codes", channel=channel,
                        operands={"folded_bias": float(bias), "input_scale": domain.scale,
                                  "weight_scale": float(weight_scale), "reason": str(exc)},
                    ) from exc
            raise
        self.requant = Requantization.prepare(
            [domain.scale * weight_scale / output.scale for weight_scale in scale.tolist()], name,
        )
        self.geometry = None
        self.groups = 1
        if self.weights.ndim != 2 or not len(self.weights):
            raise ValueError("Invalid affine weights")
        if self.bias.shape != (len(self.weights),):
            raise ValueError("Invalid affine biases")
        if layer.weight.ndim == 2:
            if input_shape != (layer.in_features,):
                raise ValueError("Unexpected dense input shape")
            self.output_shape = (layer.out_features,)
        else:
            if (input_shape[0] != layer.in_channels or layer.padding_mode != "zeros"
                    or isinstance(layer.padding, str)):
                raise ValueError("Unsupported convolution input or padding")
            self.geometry = Geometry.convolution(layer, input_shape[1:])
            self.groups = layer.groups
            self.output_shape = (layer.out_channels, *self.geometry.output)

    def accumulator_bounds(self):
        # Wide host-side arithmetic is used only to prove bounds.
        lo, hi = self.domain.centered_bounds()
        weights = self.weights.to(torch.int64)
        lower, upper = weights * lo, weights * hi
        return torch.minimum(lower, upper).sum(1), torch.maximum(lower, upper).sum(1)

    def certify(self, site):
        lo, hi = self.accumulator_bounds()
        # Every term's interval contains zero, so these bound every prefix
        # (and every reduction order), not just the completed dot product.
        _check_bounds(lo, hi, Site(site.layer, channel_axis=0), "dot_product_bound")
        lo, hi = lo + self.bias, hi + self.bias
        _check_bounds(lo, hi, Site(site.layer, channel_axis=0), "bias_bound")
        lo, hi = _requant_bounds(lo, hi, self.requant, site)
        _check_store(lo, hi, self.output, Site(site.layer, channel_axis=0))

    def __call__(self, value, site, certified):
        rows = value.unsqueeze(1) if self.geometry is None else self.geometry.patches(value, self.domain.zero)
        rows = self.domain.center(rows)
        batch, positions, _ = rows.shape
        if certified:
            outputs = torch.cat([
                torch.matmul(inputs, weights.T)
                for inputs, weights in zip(rows.chunk(self.groups, dim=-1),
                                           self.weights.chunk(self.groups), strict=True)
            ], dim=-1)
            acc = outputs.transpose(1, 2)
        else:
            # Each product is bounded by the activation and weight code widths.
            # Collect all channels before the check so diagnostic indices stay global.
            count = self.weights.shape[1]
            split = rows.view(batch, positions, self.groups, count)
            grouped = self.weights.view(self.groups, -1, count)
            acc = torch.zeros((batch, len(self.weights), positions), dtype=torch.int32)
            for term in range(count):
                product = split[..., term].unsqueeze(-1) * grouped[..., term]
                product = product.reshape(batch, positions, -1).transpose(1, 2)
                acc = checked_add(acc, product, site, f"accumulate[{term}]")
        acc = checked_add(acc, self.bias.view(1, -1, 1), site, "bias_add")
        result = self.output.store(self.requant.apply(acc, site), site)
        return result.reshape(batch, *self.output_shape)


class Add:
    def __init__(self, left, right, output, shape, name):
        self.left, self.right, self.output = left, right, output
        self.output_shape = shape
        self.shift = 15 if output.bits == 16 else 20
        common_scale = 2 * max(left.scale, right.scale)
        self.left_rescale = Requantization.prepare((left.scale / common_scale,), name)
        self.right_rescale = Requantization.prepare((right.scale / common_scale,), name)
        self.requant = Requantization.prepare((common_scale / ((1 << self.shift) * output.scale),), name)

    def certify(self, site):
        bounds = []
        for domain, rescale in ((self.left, self.left_rescale), (self.right, self.right_rescale)):
            lo, hi = (torch.tensor([v << self.shift]) for v in domain.centered_bounds())
            _check_bounds(lo, hi, Site(site.layer, channel_axis=0), "residual_input_shift_bound")
            bounds.append(_requant_bounds(lo, hi, rescale, site))
        lo, hi = bounds[0][0] + bounds[1][0], bounds[0][1] + bounds[1][1]
        _check_bounds(lo, hi, Site(site.layer, channel_axis=0), "residual_add_bound")
        lo, hi = _requant_bounds(lo, hi, self.requant, site)
        _check_store(lo, hi, self.output, Site(site.layer, channel_axis=0))

    def __call__(self, inputs, site, certified):
        a, b = inputs
        a = self.left_rescale.apply(checked_left_shift(self.left.center(a), _int(self.shift), site), site)
        b = self.right_rescale.apply(checked_left_shift(self.right.center(b), _int(self.shift), site), site)
        summed = checked_add(a, b, site, "residual_add")
        return self.output.store(self.requant.apply(summed, site), site)


class Pool:
    def __init__(self, module, domain, output, shape, name, *, average):
        self.domain, self.output = domain, output
        self.average = average
        self.same_scale = domain.scale == output.scale
        self.requant = Requantization.prepare((domain.scale / output.scale,), name)
        if average:
            dims = len(shape) - 1
            target = module.output_size
            if target != 1 and target != (1,) * dims:
                raise ValueError("Only global adaptive average pooling is supported")
            self.output_shape = (shape[0], *(1,) * dims)
            self.count = math.prod(shape[1:])
        else:
            if module.padding != 0 or module.dilation != 1 or module.ceil_mode or module.return_indices:
                raise ValueError("Unsupported max-pool geometry")
            self.kernel, self.stride = module.kernel_size, module.stride
            self.output_shape = (shape[0], (shape[1] - self.kernel) // self.stride + 1)
        if min(self.output_shape) <= 0:
            raise ValueError("Pooling has no output positions")

    def certify(self, site):
        scalar = Site(site.layer, channel_axis=0)
        if self.average:
            lo = self.count * self.domain.lower
            hi = self.count * self.domain.maximum
            # Include the rounding nudge of the integer mean.
            _check_bounds(torch.tensor([lo - self.count // 2]),
                          torch.tensor([hi + self.count // 2]), scalar, "pool_reduction_bound")
        lo, hi = (torch.tensor([v]) for v in self.domain.centered_bounds())
        lo, hi = _requant_bounds(lo, hi, self.requant, site)
        _check_store(lo, hi, self.output, scalar)

    def __call__(self, value, site, certified):
        if self.average:
            flattened = value.to(torch.int32).flatten(2)
            if certified:
                total = flattened.sum(dim=2, dtype=torch.int32)
            else:
                total = torch.zeros_like(flattened[..., 0])
                for item in flattened.unbind(dim=2):
                    total = checked_add(total, item, site, "pool_sum")
            half = self.count // 2
            nudge = torch.where(total > 0, half, -half).to(torch.int32)
            total = checked_add(total, nudge, site, "pool_rounding")
            pooled = torch.div(total, self.count, rounding_mode="trunc").reshape(len(value), *self.output_shape)
        else:
            pooled = value.unfold(2, self.kernel, self.stride).amax(dim=-1)
        centered = self.domain.center(pooled)
        # The pool lattice is the input lattice; use a separate requantizer
        # when D1 supplies a different output domain.
        adjusted = centered if self.same_scale else self.requant.apply(centered, site)
        return self.output.store(adjusted, site)
