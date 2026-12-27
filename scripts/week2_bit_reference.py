"""Experimental logical-word adapter for the frozen mixed-static NumPy reference."""
from fractions import Fraction
from types import SimpleNamespace

import numpy as np

from d2_extended_reference import StaticReference, Value, array, decode
from tinyfault.faults.masks import independent_mask


def _integer_array(values, lower, upper):
    # NumPy otherwise promotes mixed lists such as [True, 2] to integer arrays.
    if isinstance(values, (tuple, list)):
        for value in np.asarray(values, dtype=object).flat:
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError("Expected integer elements before array conversion")
    values = np.asarray(values)
    if values.dtype.kind not in "iu" or np.any(values < lower) or np.any(values > upper):
        raise ValueError(f"Expected integers in [{lower}, {upper}]")
    return values.astype(np.int64)


def signed_limits(width):
    if not isinstance(width, (int, np.integer)) or width not in (4, 8, 12, 16):
        raise ValueError("Unsupported logical width")
    width = int(width)
    return -(1 << (width - 1)), (1 << (width - 1)) - 1


def word_encode(codes, width):
    lo, hi = signed_limits(width)
    return _integer_array(codes, lo, hi) & (hi - lo)


def word_decode(words, width):
    lo, hi = signed_limits(width)
    words = _integer_array(words, 0, hi - lo)
    return np.where(words > hi, words + 2 * lo, words)


def xor_words(codes, width, mask):
    words = word_encode(codes, width)
    bits = _integer_array(mask, 0, (1 << int(width)) - 1)
    if bits.ndim and bits.shape != words.shape:
        raise ValueError("Expected a scalar mask or one mask per logical word")
    return word_decode(words ^ bits, width)


def mac_interval(weights, code_min, code_max, zero):
    """Exact endpoint interval for independent input codes, enclosing all MAC prefixes."""
    if not code_min <= zero <= code_max:
        raise ValueError("Input zero point outside domain")
    lower = upper = 0
    for weight in weights:
        a, b = int(weight) * (int(code_min) - int(zero)), int(weight) * (int(code_max) - int(zero))
        lower += min(a, b)
        upper += max(a, b)
    return lower, upper


def product_bias_code(code, bias_scale, input_scale, weight_scale):
    """Exact real-lattice compatibility, using the stored binary scales as rationals."""
    scales = tuple(Fraction(float(scale)) for scale in (bias_scale, input_scale, weight_scale))
    if any(s <= 0 for s in scales):
        raise ValueError("Scales must be positive")
    bias, activation, weight = scales
    ratio = int(code) * bias / (activation * weight)
    return ratio.numerator if ratio.denominator == 1 else None


class LogicalFaultReference(StaticReference):
    """W/B persistent and A transient logical XORs, with FP32 decode and epilogue.

    Does not inject into accumulators or scales. Integer-MAC mode is deliberately
    separate from fault injection until a faulted bound policy is approved.
    """
    def __init__(self, model):
        super().__init__(model)
        self._mask_provider = None
        self._role = None

    def _change(self, name, codes, scale, zero=0):
        width = self.widths["WAB".index(self._role)]
        # A callback must never be able to modify cached weights or the clean
        # operand to which its returned mask is applied, even on an exception.
        mask = self._mask_provider(name, self._role, codes.copy(), width)
        changed = xor_words(codes, width, mask)
        return Value(decode(changed, scale, zero), changed)

    def _module(self, name, args):
        if self._role in ("W", "B") and name in self.parameters:
            original = self.parameters[name]
            layer, weight, bias, codes, scale = original
            mod = self.modules[name]
            if self._role == "W" and codes is not None:
                weight = self._change(name, codes, scale).data
            if self._role == "B" and hasattr(mod, "codes"):
                bias = self._change(name, array(mod.codes), array(mod.scale)).data
            self.parameters[name] = (layer, weight, bias, codes, scale)
            try:
                return super()._module(name, args)
            finally:
                self.parameters[name] = original
        value = super()._module(name, args)
        if self._role == "A" and value.domain is not None and type(self.modules[name]).__name__ == "ActivationFakeQuantizer":
            changed = self._change(name, value.codes, *value.domain[:2])
            changed.domain = value.domain
            return changed
        return value

    def inject(self, data, role, mask_provider):
        if role not in ("W", "A", "B") or self.widths["WAB".index(role)] == 32:
            raise ValueError("Role lacks an eligible integer word")
        if self._role is not None:
            raise RuntimeError("Nested fault execution")
        self._role, self._mask_provider = role, mask_provider
        try:
            return self(data)
        finally:
            self._role = self._mask_provider = None


def scheduled_masks(trial, sample_ids=()):
    """Adapt the approved FM2/FM3 word generator without changing its RNG schedule."""
    def mask_tensor(name, role, codes, width):
        expected = "FM2" if role == "A" else "FM3"
        if trial.mode != expected:
            raise ValueError("Fault mode differs from the selected role")

        def for_scope(values, sample):
            spec = SimpleNamespace(key=(name, role, 0), entries=values.size, width=width)
            mask = independent_mask(trial, sample, spec)
            result = np.zeros(values.size, dtype=np.int64)
            for word in mask.words:
                result[word.entry] = word.affected
            return result.reshape(values.shape)

        if role == "A":
            return np.stack([for_scope(values, sample) for values, sample in zip(codes, sample_ids, strict=True)])
        return for_scope(codes, None)
    return mask_tensor
