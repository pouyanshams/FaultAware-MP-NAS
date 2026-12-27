"""Sparse masks in logical row-major storage order."""

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch

from .rng import PERSISTENT


ROLES = ("A", "W", "B", "Q_MULT", "Q_SHIFT")
WIDTHS = {"A": (4, 8, 16), "W": (2, 4, 8), "B": (32,), "Q_MULT": (32,), "Q_SHIFT": (32,)}
_CHUNK_WORDS = 8192
_WORD_WIDTHS = (2, 4, 8, 12, 16, 32)


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


@dataclass(frozen=True)
class TensorSpec:
    layer: str
    role: str
    slot: int
    shape: tuple
    width: int

    def __post_init__(self):
        if (self.role not in WIDTHS or not _integer(self.width)
                or self.width not in WIDTHS[self.role] or not self.layer
                or type(self.slot) is not int or self.slot < 0 or not self.shape
                or any(type(n) is not int or n < 1 for n in self.shape)):
            raise ValueError("Invalid stored integer tensor specification")

    @property
    def key(self):
        return self.layer, self.role, self.slot

    @property
    def entries(self):
        return math.prod(self.shape)


@dataclass(frozen=True)
class Scope:
    layer: str | None = None
    kinds: tuple[str, ...] = ()
    bit: int | None = None

    def __post_init__(self):
        if self.layer is not None and (not isinstance(self.layer, str) or not self.layer):
            raise ValueError("Layer filter must be a logical layer ID")
        if self.bit is not None and (type(self.bit) is not int or not 0 <= self.bit < 32):
            raise ValueError("Bit filter must be a bit position in [0, 31]")
        if isinstance(self.kinds, str):
            raise ValueError("Tensor kinds must be a sequence of role names")
        requested = frozenset(self.kinds)
        if requested - {*ROLES, "Q"}:
            raise ValueError("Unknown tensor role filter")
        if "Q" in requested:
            requested = (requested - {"Q"}) | {"Q_MULT", "Q_SHIFT"}
        object.__setattr__(self, "kinds", tuple(role for role in ROLES if role in requested))

    def select(self, trial, specs):
        if trial.mode == "FM2b" and self.bit is not None:
            raise ValueError("FM2b does not support a single-bit filter")
        natural = set(ROLES[1:] if trial.mode in ("FM3", "FM4") else ("A",))
        allowed = set(ROLES) if trial.mode == "FM1" else natural
        kinds = set(self.kinds) if self.kinds else natural
        if kinds - allowed:
            raise ValueError(f"Invalid tensor kind for {trial.mode}")
        selected = tuple(spec for spec in specs if spec.role in kinds
                         and (self.layer is None or self.layer == spec.layer)
                         and (self.bit is None or self.bit < spec.width))
        if not selected:
            raise ValueError(f"Empty eligible fault scope for {trial.mode}: {self}")
        return selected


class WordMask(NamedTuple):
    entry: int
    affected: int
    ones: int = 0


@dataclass(frozen=True)
class Mask:
    words: tuple[WordMask, ...] = ()
    stuck: bool = False
    attempted_bursts: int = 0
    length_counts: tuple[int, int, int] = (0, 0, 0)

    @property
    def affected_bits(self):
        return sum(word.affected.bit_count() for word in self.words)

    def apply(self, codes, width):
        """Apply one sparse update per signed logical word in row-major order."""
        if not _integer(width) or width not in _WORD_WIDTHS:
            raise ValueError("Unsupported signed word width")
        width = int(width)
        if (not isinstance(codes, torch.Tensor) or codes.layout != torch.strided
                or codes.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64)
                or codes.element_size() * 8 < width or codes.device.type == "meta"):
            raise ValueError("Expected a dense signed integer carrier of sufficient width")
        if not isinstance(self.words, tuple) or type(self.stuck) is not bool:
            raise ValueError("Invalid sparse mask")
        sign = 1 << (width - 1)
        # Use host integer arithmetic for MPS devices without full INT64 support.
        data = codes.cpu() if codes.device.type == "mps" else codes
        if data.numel() and data.element_size() * 8 > width:
            low, high = torch.aminmax(data)
            if int(low) < -sign or int(high) >= sign:
                raise ValueError("Input code outside signed logical range")
        if not self.words:
            return codes
        seen = set()
        for word in self.words:
            if not isinstance(word, WordMask) or not all(map(_integer, word)):
                raise ValueError("Expected integer WordMask fields")
            entry, bits, value = map(int, word)
            if entry in seen or not 0 <= entry < data.numel():
                raise ValueError("Duplicate or invalid word index")
            seen.add(entry)
            if (not 0 <= bits < 2 * sign or value < 0 or value & ~bits
                    or (not self.stuck and value)):
                raise ValueError("Invalid affected bits or stuck value")
        flat = data.contiguous().clone().view(-1)
        entries, affected, ones = zip(*self.words, strict=True)
        index = torch.tensor(entries, dtype=torch.int64, device=data.device)
        unsigned = flat[index].to(torch.int64) & ((1 << width) - 1)
        affected = torch.tensor(affected, dtype=torch.int64, device=data.device)
        if self.stuck:
            altered = (unsigned & ~affected) | torch.tensor(ones, dtype=torch.int64, device=data.device)
        else:
            altered = unsigned ^ affected
        flat[index] = ((altered ^ sign) - sign).to(codes.dtype)
        return flat.view(codes.shape).to(codes.device)


def single_flip(trial, sample, scope, specs):
    generator = trial.generator(sample, None, "single-flip")
    entry = int(generator.integers(sum(spec.entries for spec in specs)))
    for spec in specs:
        if entry < spec.entries:
            bit = scope.bit if scope.bit is not None else int(generator.integers(spec.width))
            return spec, Mask((WordMask(entry, 1 << bit),))
        entry -= spec.entries
    raise ValueError("FM1 requires a nonempty validated scope")


@lru_cache(maxsize=None)
def burst_coverage(width):
    if width not in WIDTHS["A"]:
        raise ValueError("Bursts require an activation storage width")
    coverage = []
    for bit in range(width):
        total = Fraction(0)
        for length in (2, 3, 4):
            starts = width - length + 1
            covering = sum(start <= bit < start + length for start in range(starts))
            total += Fraction(covering, starts)
        coverage.append(float(total / 3))
    return tuple(coverage)


@lru_cache(maxsize=128)
def burst_rate(entries, width, p):
    if entries < 1 or not 0 <= p < 1:
        raise ValueError("Burst calibration requires positive tensor size and BER below one")
    if p == 0:
        return 0.0
    coverage = burst_coverage(width)
    low, high = 0.0, -math.log1p(-p) / min(coverage)
    for _ in range(64):
        midpoint = (low + high) / 2
        if sum(-math.expm1(-midpoint * h) for h in coverage) / width < p:
            low = midpoint
        else:
            high = midpoint
    return entries * ((low + high) / 2)


def burst_mask(trial, sample, spec, on_burst=None):
    generator = trial.generator(sample, spec.key, "burst")
    count = int(generator.poisson(burst_rate(spec.entries, spec.width, trial.probability)))
    words = {}
    lengths = [0, 0, 0]
    for _ in range(count):
        length = int(generator.integers(2, 5))
        entry = int(generator.integers(spec.entries))
        start = int(generator.integers(spec.width - length + 1))
        words[entry] = words.get(entry, 0) | (((1 << length) - 1) << start)
        lengths[length - 2] += 1
        if on_burst is not None:
            on_burst(entry, start, length)
    return Mask(tuple(WordMask(i, bits) for i, bits in sorted(words.items())),
                attempted_bursts=count, length_counts=tuple(lengths))


def independent_mask(trial, sample, spec, bit=None):
    if not _integer(spec.width) or spec.width not in _WORD_WIDTHS:
        raise ValueError("Unsupported signed word width")
    if bit is not None and (not _integer(bit) or not 0 <= bit < spec.width):
        raise ValueError("Bit filter outside tensor width")
    if trial.mode not in ("FM2", "FM3", "FM4", "FM5"):
        raise ValueError("Independent generation requires FM2, FM3, FM4, or FM5")
    sample = None if trial.mode in PERSISTENT else sample
    stuck = trial.mode in ("FM4", "FM5")
    main = trial.generator(sample, spec.key, "faulty" if stuck else "flip")
    values = trial.generator(sample, spec.key, "stuck-value") if stuck else None
    positions = np.arange(spec.width, dtype=np.uint32) if bit is None else np.array([bit], dtype=np.uint32)
    powers = np.left_shift(np.uint32(1), positions)
    words = []
    for offset in range(0, spec.entries, _CHUNK_WORDS):
        shape = min(spec.entries - offset, _CHUNK_WORDS), len(positions)
        faulty = main.random(shape) < trial.probability
        selected = np.flatnonzero(faulty.any(axis=1))
        affected = (faulty[selected] * powers).sum(axis=1, dtype=np.uint32)
        ones = 0
        if values is not None:
            one = values.random(shape) < 0.5
            ones = ((one[selected] & faulty[selected]) * powers).sum(axis=1, dtype=np.uint32)
        for index, row in enumerate(selected):
            words.append(WordMask(offset + int(row), int(affected[index]), int(ones[index]) if stuck else 0))
    return Mask(tuple(words), stuck=stuck)
