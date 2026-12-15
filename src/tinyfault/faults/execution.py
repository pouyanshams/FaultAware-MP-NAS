"""Faulted inference through isolated views of the existing D2 graph."""

import re
from copy import copy
from dataclasses import replace

import torch

from ..integer.arithmetic import I32_MAX, IntegerExecutionError
from ..integer.operators import Add, Affine, Pool
from .masks import Mask, Scope, TensorSpec, burst_mask, independent_mask, single_flip
from .rng import PERSISTENT, sample_key
from .shortcut import CaptureAccumulator, dot_safe, single_weight


class FaultLogError(Exception):
    """A caller-supplied event sink failed during fault evaluation."""


def _bindings(simulator, step):
    """Yield stored parameter specs with their paths on the original D2 operator."""
    operation = step.operation
    if isinstance(operation, Affine):
        width = simulator._coefficients[step.name][0]
        yield TensorSpec(step.name, "W", 0, tuple(operation.weights.shape), width), ("weights",)
        yield TensorSpec(step.name, "B", 0, tuple(operation.bias.shape), 32), ("bias",)
    names = ("left_rescale", "right_rescale", "requant") if isinstance(operation, Add) else ("requant",)
    for slot, name in enumerate(names):
        params = getattr(operation, name)
        yield TensorSpec(step.name, "Q_MULT", slot, tuple(params.multiplier.shape), 32), (name, "multiplier")
        yield TensorSpec(step.name, "Q_SHIFT", slot, tuple(params.shift.shape), 32), (name, "shift")


def _storage(simulator):
    specs, bindings = [], {}
    for step in simulator.steps:
        if step.operation is None:
            continue  # Flatten is an alias and remains a D2 view.
        specs.append(TensorSpec(step.name, "A", 0, step.edge.shape, step.edge.domain.bits))
        bindings[step.name] = tuple(_bindings(simulator, step))
        specs.extend(spec for spec, _ in bindings[step.name])
    return tuple(specs), bindings


class _Boundary:
    def __init__(self, clean, operator, after, single_entry, clean_biased):
        self.clean = clean
        self.operator = operator
        self.after = after
        self.single_entry = single_entry
        self.clean_biased = clean_biased
        if isinstance(operator, Affine):
            self.safe = dot_safe(operator)
        elif isinstance(operator, Pool) and operator.average:
            self.safe = operator.count * (1 << (operator.domain.bits - 1)) + operator.count // 2 <= I32_MAX
        else:
            self.safe = True

    def __call__(self, value, site, certified):
        if self.single_entry is not None:
            stored = single_weight(self.clean, self.operator, self.single_entry, value, site,
                                   faulty_dot_safe=self.safe, clean_biased=self.clean_biased)
        else:
            stored = self.operator(value, site, self.safe)
        return self.after(stored)


class _AddBoundary(_Boundary, Add):
    """Preserve D2's dispatch for its two-input residual operator."""


class FaultTrial:
    """A validated D2 fault scope and its reproducible masks.

    A logger receives JSON-serializable injection and outcome records. Join them
    by trial digest and sample ID, or by the trial alone for persistent masks.
    """

    def __init__(self, simulator, model, checkpoint_sha256, trial, scope=Scope()):
        if model not in {"M1", "M2", "M3", "M4", "M5"}:
            raise ValueError(f"Unknown model {model}")
        if not isinstance(checkpoint_sha256, str) or not re.fullmatch("[0-9a-f]{64}", checkpoint_sha256):
            raise ValueError("Checkpoint identity must be a lowercase SHA-256")
        self.simulator = simulator
        self.model = model
        self.checkpoint_sha256 = checkpoint_sha256
        self.trial = trial
        self.scope = scope
        self.tensors, self._bindings = _storage(simulator)
        self.eligible = scope.select(trial, self.tensors)
        self._by_key = {spec.key: spec for spec in self.eligible}
        self._persistent = {}
        if trial.mode in PERSISTENT:
            self._persistent = {spec.key: independent_mask(trial, None, spec, scope.bit)
                                for spec in self.eligible}

    def _context(self):
        return {
            "model": self.model, "checkpoint_sha256": self.checkpoint_sha256,
            "quantization_sha256": self.simulator.quantization_sha256,
            "training_seed": self.trial.training_seed, "trial_index": self.trial.trial_index,
            "fault_model": self.trial.mode, "ber": self.trial.ber, "trial_sha256": self.trial.digest.hex(),
            "scope": {"layer": self.scope.layer, "kinds": self.scope.kinds, "bit": self.scope.bit},
        }

    def _log(self, log, record_type, sample, **record):
        if log is not None:
            try:
                log({**self._context(), "record_type": record_type, "sample_id": sample, **record})
            except Exception as exc:
                raise FaultLogError(f"Fault event sink failed: {exc}") from exc

    def _tensor_log(self, log, record_type, spec, sample, **record):
        self._log(log, record_type, sample, layer=spec.layer, tensor_id=spec.key,
                  tensor_kind=spec.role, shape=spec.shape, storage_width=spec.width,
                  mask_sample_id=None if self.trial.mode in PERSISTENT else sample, **record)

    def _apply(self, value, spec, mask, sample, log):
        altered = mask.apply(value, spec.width)
        if log is None or not mask.words:
            return altered
        clean_flat, fault_flat = value.reshape(-1), altered.reshape(-1)
        for word in mask.words:
            clean, faulty = int(clean_flat[word.entry]), int(fault_flat[word.entry])
            bits = word.affected
            while bits:
                selected = bits & -bits
                self._tensor_log(log, "injection", spec, sample, entry_index=word.entry,
                                 bit_position=selected.bit_length() - 1, clean_code=clean,
                                 faulty_code=faulty, stuck_at=int(bool(word.ones & selected)) if mask.stuck else None)
                bits ^= selected
        return altered

    def _mask(self, spec, sample, masks, log):
        if self.trial.mode in PERSISTENT or self.trial.mode == "FM1":
            return masks.get(spec.key, Mask())
        if self.trial.mode == "FM2":
            return independent_mask(self.trial, sample, spec, self.scope.bit)

        def trace_burst(entry, start, length):
            self._tensor_log(log, "burst", spec, sample, entry_index=entry, start_bit=start, length=length)

        mask = burst_mask(self.trial, sample, spec, trace_burst if log is not None else None)
        if log is not None:
            eligible_bits = spec.entries * spec.width
            self._tensor_log(log, "burst_summary", spec, sample, attempted_bursts=mask.attempted_bursts,
                             length_counts=dict(zip((2, 3, 4), mask.length_counts, strict=True)),
                             distinct_flipped_bits=mask.affected_bits, eligible_bits=eligible_bits,
                             realized_ber=mask.affected_bits / eligible_bits)
        return mask

    def _activation(self, result, layer, samples, masks, log):
        spec = self._by_key.get((layer, "A", 0))
        if spec is None:
            return result
        altered = []
        changed = False
        for sample, row in zip(samples, result, strict=True):
            mask = self._mask(spec, sample, masks, log)
            # Persistent cells share a mask, but actual clean/faulty code pairs
            # can vary per input. Keep each application associated with its input.
            updated = self._apply(row, spec, mask, sample, log)
            altered.append(updated)
            changed |= bool(mask.words)
        return torch.stack(altered) if changed else result

    def _parameters(self, step, samples, masks, log):
        view = copy(step.operation)
        trace_sample = samples[0] if self.trial.mode == "FM1" else None
        for spec, path in self._bindings[step.name]:
            mask = masks.get(spec.key)
            if mask is None or not mask.words:
                continue
            field = getattr(view, path[0])
            if len(path) == 1:
                updated = self._apply(field, spec, mask, trace_sample, log)
            else:
                value = self._apply(getattr(field, path[1]), spec, mask, trace_sample, log)
                updated = replace(field, **{path[1]: value})
            setattr(view, path[0], updated)
        return view

    @staticmethod
    def _single_entry(masks):
        active_weights = [(key, mask) for key, mask in masks.items() if key[1] == "W" and mask.words]
        if len(active_weights) == 1:
            key, mask = active_weights[0]
            if not mask.stuck and mask.affected_bits == 1:
                return key[0], mask.words[0].entry
        return None, None

    def _baseline(self, codes, samples, capture_layers, allow_uncertified):
        captured = {}
        graph = copy(self.simulator)
        graph.steps = []
        for step in self.simulator.steps:
            if step.name in capture_layers:
                operator = copy(step.operation)
                indices = capture_layers[step.name]

                def capture(acc, layer=step.name, rows=indices):
                    for i in rows:
                        captured[i, layer] = acc[i:i + 1].clone()

                operator.requant = CaptureAccumulator(operator.requant, capture)
                step = replace(step, operation=operator)
            graph.steps.append(step)
        baseline = graph.run(codes, sample_ids=samples, allow_uncertified=allow_uncertified)
        return baseline, captured

    def _execute(self, codes, samples, masks, log, allow_uncertified, use_shortcut, clean_acc=None):
        single_layer, entry = self._single_entry(masks) if use_shortcut else (None, None)
        graph = copy(self.simulator)
        graph.steps = []
        for step in self.simulator.steps:
            operation = step.operation
            if operation is None:
                graph.steps.append(step)
                continue
            faulty = self._parameters(step, samples, masks, log)
            boundary = _AddBoundary if isinstance(operation, Add) else _Boundary

            def after(stored, layer=step.name):
                return self._activation(stored, layer, samples, masks, log)

            wrapped = boundary(operation, faulty, after, entry if step.name == single_layer else None,
                               clean_acc if step.name == single_layer else None)
            graph.steps.append(replace(step, operation=wrapped))
        return graph.run(codes, sample_ids=samples, allow_uncertified=allow_uncertified)

    @torch.no_grad()
    def run(self, codes, sample_ids, *, log=None, allow_uncertified=False, use_shortcut=True, enabled=True):
        """Run encoded CPU inputs. The original graph and all tensor contents stay intact."""
        samples = tuple(sample_key(self.model, key) for key in sample_ids)
        if codes.ndim == 0 or not len(codes) or len(samples) != len(codes):
            raise ValueError("Exactly one stable ID is required for every input")
        if not enabled or (self.trial.mode != "FM1" and not self.trial.probability and log is None):
            return self.simulator.run(codes, sample_ids=samples, allow_uncertified=allow_uncertified)
        singles = [single_flip(self.trial, sample, self.scope, self.eligible) for sample in samples
                   ] if self.trial.mode == "FM1" else []
        capture_layers = {}
        baseline = None
        if log is not None and self.model != "M3":
            if use_shortcut:
                for i, (spec, _) in enumerate(singles):
                    if spec.role == "W":
                        capture_layers.setdefault(spec.layer, []).append(i)
            baseline, captured = self._baseline(codes, samples, capture_layers, allow_uncertified)
        else:
            captured = {}
        try:
            if singles:
                parts = []
                for i, (sample, row, (spec, mask)) in enumerate(zip(samples, codes, singles, strict=True)):
                    parts.append(self._execute(row.unsqueeze(0), (sample,), {spec.key: mask},
                                               log, allow_uncertified, use_shortcut, captured.get((i, spec.layer))))
                result = torch.cat(parts)
            else:
                result = self._execute(codes, samples, self._persistent, log, allow_uncertified, use_shortcut)
        except IntegerExecutionError as exc:
            self._log(log, "execution_error", exc.diagnostic["sample"], decision_changed=None,
                      diagnostic=exc.diagnostic)
            raise
        if baseline is not None:
            for sample, clean, faulty in zip(samples, baseline.argmax(dim=1), result.argmax(dim=1), strict=True):
                self._log(log, "decision", sample, clean_class=int(clean), faulty_class=int(faulty),
                          decision_changed=bool(clean != faulty))
        return result

    @torch.no_grad()
    def score_clip(self, features, clip_id, *, batch_size=512, log=None, allow_uncertified=False):
        """Compare the original ToyCar reconstruction score on a complete ordered clip."""
        from ..datasets.toycar import clip_score

        if self.model != "M3" or not isinstance(clip_id, str) or not len(features) or batch_size < 1:
            raise ValueError("Expected a complete M3 feature clip and positive batch size")
        domain = self.simulator.output_domain
        clean, faulty = [], []
        offset = 0
        for batch in features.split(batch_size):
            samples = [(clip_id, i) for i in range(offset, offset + len(batch))]
            codes = self.simulator.encode_input(batch)
            clean.append(self.simulator.run(codes, sample_ids=samples, allow_uncertified=allow_uncertified))
            faulty.append(self.run(codes, samples, log=log, allow_uncertified=allow_uncertified))
            offset += len(batch)
        clean_reconstruction = (torch.cat(clean).to(torch.int32) - domain.zero).float() * domain.scale
        faulty_reconstruction = (torch.cat(faulty).to(torch.int32) - domain.zero).float() * domain.scale
        clean_score = clip_score(features.numpy(), clean_reconstruction.numpy())
        faulty_score = clip_score(features.numpy(), faulty_reconstruction.numpy())
        record = dict(clean_score=clean_score, faulty_score=faulty_score, score_change=faulty_score - clean_score,
                      windows=offset)
        self._log(log, "clip_score", clip_id, **record)
        return record
