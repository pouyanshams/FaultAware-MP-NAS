"""Archived Seed 2027 FM2/FM3 placement and sparse mask accounting."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch

from d2_extended_reference import StaticReference, Value, array, decode
from tinyfault.faults.masks import independent_mask
from tinyfault.faults.rng import Trial


class FaultPlacement(StaticReference):
    """Historical placement and clean-state restoration."""
    role = None

    def _module(self, name, args):
        if name in self.parameters and self.role in ('W', 'B'):
            original = self.parameters[name]
            layer, weight, bias, codes, scale = original
            module = self.modules[name]
            if self.role == 'W' and codes is not None:
                weight = self.change(name, 'W', codes, scale).data
            if self.role == 'B' and hasattr(module, 'codes'):
                bias = self.change(name, 'B', array(module.codes), array(module.scale)).data
            self.parameters[name] = (layer, weight, bias, codes, scale)
            try:
                return super()._module(name, args)
            finally:
                self.parameters[name] = original
        value = super()._module(name, args)
        if self.role == 'A' and type(self.modules[name]).__name__ == 'ActivationFakeQuantizer':
            changed = self.change(name, 'A', value.codes, *value.domain[:2])
            changed.domain = value.domain
            return changed
        return value


class MeasuredReference(FaultPlacement):
    """Preserve seed-42 XOR and decode, with mask accounting by site and bit."""
    role = None

    def change(self, name, role, codes, scale, zero=0):
        width = self.widths["WAB".index(role)]
        spec = SimpleNamespace(key=(name,role,0),entries=codes[0].size if role=="A" else codes.size,width=width)
        counts = Counter()
        changes = []

        def apply(value,sample):
            mask = independent_mask(self.trial,sample,spec)
            changed = mask.apply(torch.from_numpy(value),width).numpy()
            xor = (changed.astype(np.int64)^value.astype(np.int64)) & ((1<<width)-1)
            for bit in range(width):
                counts[bit] += int(np.count_nonzero(xor & (1<<bit)))
            assert int(np.bitwise_count(xor).sum()) == mask.affected_bits
            flat=np.flatnonzero(xor.reshape(-1))
            if flat.size:
                changes.append(dict(sample_id=sample,indices=flat.tolist(),
                    xor_mask=xor.reshape(-1)[flat].tolist(),
                    original=value.reshape(-1)[flat].tolist(),
                    modified=changed.reshape(-1)[flat].tolist()))
            return changed

        result = (np.stack([apply(c,s) for c,s in zip(codes,self.sample_ids,strict=True)])
                  if role=="A" else apply(codes,None))
        self.sites[name] = dict(eligible_bits=codes.size*width,flip_counts=[counts[i] for i in range(width)],width=width,shape=list(codes.shape),changes=changes)
        return Value(decode(result,scale,zero),result)


def replay_trial(model, features, sample_ids, seed, role, ber, repeat):
    """Return ordered clean/faulty logits and sparse before/after logical codes.

    Use the frozen quantized graph, quantizer state and validation feature order
    for the experiment. Callers supply their authorized data and checkpoint.
    """
    if role not in "WAB" or len(role) != 1:
        raise ValueError("Expected a single W, A, or B role")
    reference = MeasuredReference(model)
    if reference.widths["WAB".index(role)] == 32:
        raise ValueError("Role uses FP32 pass-through")
    reference.sample_ids = tuple(sample_ids)
    if len(reference.sample_ids) != len(features):
        raise ValueError("Sample identities must match the ordered fixture")
    clean = reference(features)
    reference.trial = Trial(seed, repeat, "FM2" if role == "A" else "FM3", ber)
    reference.role = role
    reference.sites = {}
    try:
        faulty = reference(features)
        return clean, faulty, reference.sites
    finally:
        reference.role = None
