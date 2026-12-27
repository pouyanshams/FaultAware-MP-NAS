"""Independent static mixed arithmetic oracle. No training or deployment claim.

NumPy encoding and explicit patch dot products do not call production quantizers,
PyTorch convolution/linear/pool kernels, or the QAT model's forward method.
"""
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import fx, nn

VERSION = "extended-static-numpy-v1"
WIDTHS = (4, 8, 12, 16)
PROFILES = {f"{g}{b}": tuple(b if g in (axis, "Joint") else 32 for axis in "WAB")
            for g in ("W", "A", "B", "Joint") for b in WIDTHS}


def ranges(bits, kind):
    if bits not in WIDTHS or kind not in ("W", "A", "B"):
        raise ValueError("Invalid quantization width/domain")
    h = (1 << (bits - 1)) - 1
    return (-h - (kind == "A" and bits != 16), h)


def encode(value, scale, zero, lo, hi):
    value, scale = np.asarray(value, dtype=np.float64), np.asarray(scale, dtype=np.float64)
    if not np.isfinite(value).all() or not (np.isfinite(scale) & (scale > 0)).all():
        raise ValueError("Nonfinite value or invalid scale")
    if np.any(np.asarray(zero) < lo) or np.any(np.asarray(zero) > hi):
        raise ValueError("Invalid zero point")
    v = value / scale
    if not np.isfinite(v).all():
        raise OverflowError("Nonfinite quantization quotient")
    # Independent half-away rule; no call into production round_half_away.
    fraction, integer = np.modf(np.abs(v))
    rounded = np.copysign(integer + (fraction >= 0.5), v)
    return np.clip(rounded + zero, lo, hi).astype(np.int64)


def decode(codes, scale, zero=0):
    # Campaign reconstructs in FP32, not in FP64 product-scale arithmetic.
    out = (np.asarray(codes, dtype=np.int64) - zero).astype(np.float32) * np.asarray(scale, dtype=np.float32)
    if not np.isfinite(out).all():
        raise OverflowError("Nonfinite reconstructed value")
    return out


def array(value):
    return value.detach().cpu().numpy().copy()


def dot_affine(x, weight, layer):
    """Explicit NumPy patch matrices; float64 oracle or checked int64 MACs."""
    if isinstance(layer, nn.Linear):
        return x @ weight.T
    ndim = x.ndim - 2
    kernel, stride, dilation = layer.kernel_size, layer.stride, layer.dilation
    if ndim not in (1, 2) or layer.padding_mode != "zeros":
        raise ValueError("Unsupported convolution")
    if type(layer).__name__ == "SameConv2d":
        padding = []
        for size, k, st, di in zip(x.shape[2:], kernel, stride, dilation):
            total = max((math.ceil(size / st) - 1) * st + di * (k - 1) + 1 - size, 0)
            padding.append((total // 2, total - total // 2))
    else:
        if isinstance(layer.padding, str):
            raise ValueError("Unsupported string padding")
        padding = [(v, v) for v in layer.padding]
    x = np.pad(x, [(0, 0), (0, 0), *padding])
    extent = tuple(di * (k - 1) + 1 for k, di in zip(kernel, dilation))
    patches = np.lib.stride_tricks.sliding_window_view(x, extent, axis=tuple(range(2, 2 + ndim)))
    patches = patches[(slice(None), slice(None), *[slice(None, None, v) for v in stride],
                       *[slice(None, None, v) for v in dilation])]
    spatial = patches.shape[2:2 + ndim]
    outputs = []
    ci, co = weight.shape[1], weight.shape[0] // layer.groups
    for group in range(layer.groups):
        part = patches[:, group * ci:(group + 1) * ci]
        order = (0, *range(2, 2 + ndim), 1, *range(2 + ndim, 2 + 2 * ndim))
        rows = part.transpose(order).reshape(-1, int(ci * np.prod(kernel)))
        values = rows @ weight[group * co:(group + 1) * co].reshape(co, -1).T
        values = values.reshape(x.shape[0], *spatial, co)
        outputs.append(np.moveaxis(values, -1, 1))
    return np.concatenate(outputs, axis=1)


def accumulator_bounds(weight_codes, input_min, input_max, zero):
    """Conservative per-channel bound, Python integers before any INT64 MAC."""
    maximum = max(abs(int(input_min) - int(zero)), abs(int(input_max) - int(zero)))
    bounds = [sum(abs(int(x)) for x in row) * maximum
              for row in weight_codes.reshape(len(weight_codes), -1)]
    return dict(maximum=max(bounds), int32_safe=max(bounds) <= 2**31 - 1,
                int64_safe=max(bounds) <= 2**63 - 1, per_channel=bounds)


@dataclass
class Value:
    data: np.ndarray
    codes: np.ndarray | None = None
    domain: tuple | None = None  # scale, zero, lo, hi


class StaticReference:
    """Frozen code/decode graph; FP32 values, independent FP64 dot reductions.

    joint_codes uses exact checked INT64 code MACs and a floating epilogue.
    Neither mode implements TFLM Q31 requantization or a fully integer graph.
    """
    def __init__(self, model, *, joint_codes=False):
        if model.profile not in PROFILES or any(m.training for m in model.modules()):
            raise ValueError("Requires frozen supported eval graph")
        self.widths = PROFILES[model.profile]
        if joint_codes and model.profile.startswith("Joint") is False:
            raise ValueError("Integer MAC diagnostic requires Joint profile")
        self.joint_codes = joint_codes
        self.graph = model.body.network if hasattr(model.body, "network") else model.body
        self.modules = dict(self.graph.named_modules())
        self.bounds = {}
        self.saturation = {}
        self.parameters = {}
        for name, mod in self.modules.items():
            if hasattr(mod, "affine"):
                affine = mod.affine
                w = array(affine.weight)
                quant = getattr(mod, "weight_quantizer", None)
                codes = scale = None
                if hasattr(quant, "bits"):
                    scale = array(quant.scale).reshape(-1, *([1] * (w.ndim - 1)))
                    codes = encode(w, scale, 0, *ranges(quant.bits, "W"))
                    w = decode(codes, scale)
                if hasattr(mod, "codes"):
                    bc, bs = array(mod.codes), array(mod.scale)
                    lo, hi = ranges(mod.bits, "B")
                    if not np.issubdtype(bc.dtype, np.integer) or (bc < lo).any() or (bc > hi).any() or not (np.isfinite(bs) & (bs > 0)).all():
                        raise ValueError("Invalid narrow bias representation")
                    bias = decode(bc, bs)
                else:
                    bias = None if affine.bias is None else array(affine.bias)
                self.parameters[name] = (affine, w, bias, codes, scale)
            elif isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                self.parameters[name] = (mod, array(mod.weight), None if mod.bias is None else array(mod.bias), None, None)

    def _module(self, name, args):
        mod = self.modules[name]
        x = args[0]
        if name in self.parameters:
            layer, w, b, wc, ws = self.parameters[name]
            if wc is not None and x.codes is not None:
                sc, ze, lo, hi = x.domain
                bound = accumulator_bounds(wc, lo, hi, ze)
                self.bounds[name] = bound
                if not bound['int64_safe']:
                    raise OverflowError("Unrepresentable INT64 MAC bound")
            if self.joint_codes:
                if wc is None or x.codes is None:
                    raise ValueError("Missing integer operand in Joint path")
                acc = dot_affine(x.codes - int(x.domain[1]), wc, layer)
                scale = float(x.domain[0]) * ws.reshape(-1).astype(np.float64)
                shape = (1, -1, *([1] * (acc.ndim - 2)))
                out = acc.astype(np.float64) * scale.reshape(shape)
            else:
                out = dot_affine(x.data.astype(np.float64), w.astype(np.float64), layer)
            if b is not None:
                out += b.astype(np.float64).reshape(1, -1, *([1] * (out.ndim - 2)))
            return Value(out.astype(np.float32))
        if type(mod).__name__ == "ActivationFakeQuantizer":
            if int(mod.updates) <= 0:
                raise ValueError("Uninitialized observer")
            sc, ze = float(mod.scale), int(mod.zero_point)
            lo, hi = ranges(mod.bits, "A")
            if mod.bits == 16 and ze != 0:
                raise ValueError("A16 zero point must be zero")
            codes = encode(x.data, sc, ze, lo, hi)
            # Endpoint occupancy is not the same as actual clipping.
            self.saturation[name] = dict(boundary=int(((codes == lo) | (codes == hi)).sum()), elements=codes.size)
            return Value(decode(codes, sc, ze), codes, (sc, ze, lo, hi))
        if isinstance(mod, (nn.Identity, nn.Dropout)):
            return x
        if isinstance(mod, nn.ReLU):
            return Value(np.maximum(x.data, np.float32(0)))
        if isinstance(mod, nn.Flatten):
            start, end = mod.start_dim, mod.end_dim % x.data.ndim
            shape = (*x.data.shape[:start], int(np.prod(x.data.shape[start:end + 1])), *x.data.shape[end + 1:])
            return Value(x.data.reshape(shape), None if x.codes is None else x.codes.reshape(shape), x.domain)
        if isinstance(mod, nn.MaxPool1d):
            if mod.padding or mod.ceil_mode or mod.dilation != 1:
                raise ValueError("Unsupported max pooling")
            k, s = mod.kernel_size, mod.stride or mod.kernel_size
            values = np.lib.stride_tricks.sliding_window_view(x.data, k, axis=-1)[..., ::s, :].max(-1)
            return Value(values)
        if isinstance(mod, (nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d)):
            if mod.output_size not in (1, (1, 1)):
                raise ValueError("Only frozen global pooling is supported")
            return Value(x.data.mean(axis=tuple(range(2, x.data.ndim)), keepdims=True, dtype=np.float64).astype(np.float32))
        raise ValueError(f"Unsupported module {name}: {type(mod).__name__}")

    def __call__(self, data, *, trace=False):
        if torch.is_tensor(data):
            if data.device.type != "cpu" or data.dtype != torch.float32:
                raise ValueError("CPU FP32 input required")
            data = array(data)
        if data.dtype != np.float32 or not np.isfinite(data).all():
            raise ValueError("Finite FP32 input required")
        env, stages = {}, {}
        def resolve(arg):
            return fx.map_arg(arg, lambda n: env[n])
        for node in self.graph.graph.nodes:
            if node.op == "placeholder":
                val = Value(data.copy())
            elif node.op == "get_attr":
                val = None  # Dead scale arguments retained by frozen FX graph.
            elif node.op == "call_module":
                val = self._module(str(node.target), resolve(node.args))
            elif node.op == "output":
                result = resolve(node.args)[0].data
                if not np.isfinite(result).all():
                    raise OverflowError("Nonfinite output")
                return (result, stages) if trace else result
            else:
                raise ValueError(f"Unsupported FX operation {node.op}/{node.target}")
            env[node] = val
            if trace and isinstance(val, Value):
                stages[node.name] = val.data.copy()
        raise ValueError("No graph output")
