"""Canonical trial and independent PCG64 stream identities for D4."""

import hashlib
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

import numpy as np

from ..utils.io import canonical_json


MODES = frozenset(("FM1", "FM2", "FM2b", "FM3", "FM4", "FM5"))
PERSISTENT = frozenset(("FM3", "FM4", "FM5"))


def canonical_ber(value):
    if not isinstance(value, (str, int, float, Decimal)) or isinstance(value, bool):
        raise ValueError("BER must be a decimal in [0, 1]")
    try:
        decimal = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("BER must be a decimal in [0, 1]") from exc
    if not decimal.is_finite() or not 0 <= decimal <= 1:
        raise ValueError("BER must be a decimal in [0, 1]")
    if not decimal:
        return "0"
    plain = format(decimal, "f")
    return plain.rstrip("0").rstrip(".") if "." in plain else plain


@dataclass(frozen=True)
class Trial:
    training_seed: int
    trial_index: int
    mode: str
    ber: str | None = None

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in (self.training_seed, self.trial_index)):
            raise ValueError("Training seed and trial index must be nonnegative integers")
        if self.mode not in MODES:
            raise ValueError(f"Unknown fault mode {self.mode}")
        if self.mode == "FM1":
            if self.ber is not None:
                raise ValueError("FM1 requires null BER")
        else:
            object.__setattr__(self, "ber", canonical_ber(self.ber))
            if self.mode == "FM2b" and self.probability >= 1:
                raise ValueError("FM2b requires binary64 BER below one for a finite Poisson rate")

    @property
    def probability(self):
        return float(self.ber)

    @property
    def digest(self):
        identity = [self.training_seed, self.trial_index, self.mode, self.ber]
        return hashlib.sha256(b"tinyfault:fault:trial:v1\x00" + canonical_json(identity).encode("utf-8")).digest()

    def stream_digest(self, sample_key, tensor_key, purpose):
        key = canonical_json([sample_key, tensor_key, purpose]).encode("utf-8")
        return hashlib.sha256(b"tinyfault:fault:stream:v1\x00" + self.digest + key).digest()

    def generator(self, sample_key, tensor_key, purpose):
        if np.__version__ != "2.3.4":
            raise RuntimeError(f"D4 requires NumPy 2.3.4, found {np.__version__}")
        seed = int.from_bytes(self.stream_digest(sample_key, tensor_key, purpose), "big")
        return np.random.Generator(np.random.PCG64(seed))


def sample_key(model, sample):
    if model == "M3":
        if (not isinstance(sample, (tuple, list)) or len(sample) != 2
                or not isinstance(sample[0], str) or type(sample[1]) is not int or sample[1] < 0):
            raise ValueError("M3 input IDs must be (clip ID, zero-based window index)")
        sample[0].encode("utf-8")
        return tuple(sample)
    if not isinstance(sample, str):
        raise ValueError("Input IDs must be exact UTF-8 strings")
    sample.encode("utf-8")
    return sample
