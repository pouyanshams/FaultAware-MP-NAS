"""Lower the existing D1 graph to integer storage boundaries and operators."""

import copy
import hashlib
import math
import operator
from dataclasses import dataclass, replace

import torch
from torch import nn

from ..qat.model import QATAffine
from ..qat.quantizers import ActivationFakeQuantizer
from ..utils.io import canonical_json
from .arithmetic import IntegerExecutionError, Site
from .operators import Add, Affine, Domain, Pool


SIMULATOR_VERSION = 1


@dataclass(frozen=True)
class Edge:
    slot: str
    shape: tuple
    domain: Domain
    observer: str | None = None

    @property
    def storage_site(self):
        return self.observer or self.slot


@dataclass(frozen=True)
class Pending:
    name: str
    operation: str
    inputs: tuple = ()
    module: nn.Module | None = None
    relu: bool = False


@dataclass
class Step:
    edge: Edge
    inputs: tuple
    operation: object
    name: str
    certified: bool = True


class IntegerSimulator:
    """Frozen CPU graph with int8/int16 storage and checked int32 execution."""

    @torch.no_grad()
    def __init__(self, model, input_shape):
        self.input_shape = tuple(input_shape)
        self.steps = []
        self.violations = []
        self.output_edge = None
        self.input_quantizer = None
        self.domains = {}
        self._coefficients = {}
        if any(module.training for module in model.modules()):
            raise IntegerExecutionError("unsupported", "input", "observers_must_be_frozen")
        if any(p.device.type != "cpu" for p in model.parameters()):
            raise IntegerExecutionError("unsupported", "input", "cpu_model_required")
        if int(model.clipping_epoch) < 0:
            raise IntegerExecutionError("unsupported", "input", "clipping_must_be_initialized")
        self._lower(model.network)
        if self.input_quantizer is None or self.output_edge is None:
            raise IntegerExecutionError("unsupported", "graph", "missing_input_or_output")
        self.quantizer_version = model.get_extra_state()["version"]
        self.quantization_sha256 = self._digest()

    @property
    def certification(self):
        return {
            "status": "uncertified" if self.violations else "certified",
            "scope": "clean activation code ranges",
            "operators": [
                {"layer": step.name, "status": "certified" if step.certified else "uncertified"}
                for step in self.steps if step.operation is not None
            ],
            "violations": list(self.violations),
        }

    @property
    def output_domain(self):
        return self.output_edge.domain

    def _digest(self):
        digest = hashlib.sha256()
        digest.update(canonical_json({
            "simulator_version": SIMULATOR_VERSION,
            "quantizer_version": self.quantizer_version,
            "input_shape": self.input_shape,
            "domains": {slot: vars(domain) for slot, domain in self.domains.items()},
            "steps": [(s.name, s.inputs, s.edge.slot, s.edge.shape, type(s.operation).__name__) for s in self.steps],
        }).encode())
        for name, coefficients in sorted(self._coefficients.items()):
            digest.update(canonical_json([name, coefficients]).encode())
        return digest.hexdigest()

    def _store(self, slot, pending, observer):
        if not isinstance(pending, Pending):
            raise ValueError("A storage boundary requires an integer producer")
        if int(observer.updates) <= 0:
            raise ValueError("Uninitialized activation observer")
        domain = Domain(observer.bits, float(observer.scale), int(observer.zero_point), pending.relu)
        self.domains[slot] = domain
        if pending.operation == "input":
            if self.input_quantizer is not None:
                raise ValueError("Multiple model inputs")
            self.input_quantizer = copy.deepcopy(observer)
            self.input_slot = slot
            return Edge(slot, self.input_shape, domain)
        inputs = pending.inputs
        if not all(isinstance(edge, Edge) for edge in inputs):
            raise ValueError("An integer operator received an unstored input")
        first = inputs[0]
        name = pending.name
        if pending.operation == "affine":
            affine = Affine(pending.module, first.domain, domain, first.shape, name)
            operation = affine
            self._coefficients[name] = [
                pending.module.weight_quantizer.bits, pending.module.weight_quantizer.scale.tolist(),
                affine.weights.tolist(), affine.bias.tolist(),
                affine.requant.multiplier.tolist(), affine.requant.shift.tolist(),
            ]
        elif pending.operation == "add":
            if first.shape != inputs[1].shape:
                raise ValueError("Broadcast residual additions are outside the frozen graphs")
            operation = Add(first.domain, inputs[1].domain, domain, first.shape, name)
        else:
            operation = Pool(pending.module, first.domain, domain, first.shape, name,
                             average=pending.operation == "average")
        edge = Edge(slot, operation.output_shape, domain)
        step = Step(edge, tuple(e.slot for e in inputs), operation, name)
        try:
            operation.certify(Site(name))
        except IntegerExecutionError as exc:
            step.certified = False
            self.violations.append({**exc.diagnostic, "status": "uncertified"})
        self.steps.append(step)
        return edge

    def _lower(self, network):
        nodes = {}
        for node in network.graph.nodes:
            name = str(node.target)
            try:
                if node.op == "placeholder":
                    value = Pending(name, "input")
                elif node.op == "get_attr":
                    # D1 passes an observer scale to each affine. Integer
                    # lowering reads the same scale from the incoming domain.
                    if not (name.startswith("activation_quantizers.") and name.endswith(".scale")):
                        raise ValueError("Unexpected graph attribute")
                    value = name.removesuffix(".scale")
                elif node.op == "call_module":
                    module = network.get_submodule(name)
                    source = nodes[node.args[0]]
                    if isinstance(module, ActivationFakeQuantizer):
                        value = self._store(name, source, module)
                    elif isinstance(module, QATAffine):
                        if not isinstance(source, Edge) or source.storage_site != nodes[node.args[1]]:
                            raise ValueError("D1 affine input scale differs from the source domain")
                        value = Pending(name, "affine", (source,), module)
                    elif isinstance(module, nn.ReLU) and isinstance(source, Pending):
                        value = replace(source, relu=True)
                    elif isinstance(module, (nn.Identity, nn.Dropout)):
                        value = source
                    elif isinstance(module, nn.MaxPool1d):
                        value = Pending(name, "max", (source,), module)
                    elif isinstance(module, (nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d)):
                        value = Pending(name, "average", (source,), module)
                    elif isinstance(module, nn.Flatten) and (module.start_dim, module.end_dim) == (1, -1):
                        value = self._flatten(node.name, source)
                    else:
                        raise ValueError(f"Unsupported module {type(module).__name__}")
                elif node.op == "call_function" and node.target is operator.add:
                    value = Pending(node.name, "add", tuple(nodes[n] for n in node.args))
                elif node.op == "call_method" and node.target == "flatten" and node.args[1:] == (1,):
                    value = self._flatten(node.name, nodes[node.args[0]])
                elif node.op == "output":
                    self.output_edge = nodes[node.args[0]]
                    if not isinstance(self.output_edge, Edge):
                        raise ValueError("Model output is not a stored integer tensor")
                    continue
                else:
                    raise ValueError(f"Unsupported FX operator {node.op}")
            except (ValueError, KeyError, IndexError, TypeError, RuntimeError) as exc:
                if isinstance(exc, IntegerExecutionError):
                    raise
                cause = {"reason": str(exc)}
                if node.op == "call_module" and isinstance(nodes.get(node.args[0]), Pending):
                    name = nodes[node.args[0]].name
                raise IntegerExecutionError("unsupported", name, "lower_graph", operands=cause) from exc
            nodes[node] = value

    def _flatten(self, name, source):
        edge = Edge(name, (math.prod(source.shape),), source.domain, source.storage_site)
        self.steps.append(Step(edge, (source.slot,), None, name))
        return edge

    def encode_input(self, features):
        if features.dtype != torch.float32 or features.device.type != "cpu" or not torch.isfinite(features).all():
            raise ValueError("Input encoding requires finite CPU FP32 features")
        return self.input_quantizer.encode(features)

    @torch.no_grad()
    def run(self, codes, *, sample_ids=None, allow_uncertified=False, capture=None):
        """Execute a batch of already encoded inputs, returning stored output codes."""
        if self.violations and not allow_uncertified:
            raise IntegerExecutionError(**self.violations[0])
        domain = self.domains[self.input_slot]
        if (codes.device.type != "cpu" or codes.dtype != domain.dtype or codes.ndim == 0
                or tuple(codes.shape[1:]) != self.input_shape or len(codes) == 0):
            raise IntegerExecutionError("unsupported", "input", "input_code_shape_or_dtype",
                                        operands={"shape": tuple(codes.shape), "dtype": str(codes.dtype)})
        samples = tuple(range(len(codes))) if sample_ids is None else tuple(sample_ids)
        if len(samples) != len(codes):
            raise ValueError("Sample IDs must match the batch size")
        Site("input", samples).require(
            (codes >= domain.lower) & (codes <= domain.maximum),
            "input_code_range", code=codes, lower=domain.lower, upper=domain.maximum,
        )
        values = {self.input_slot: codes}
        if capture is not None:
            capture[self.input_slot] = codes
        for step in self.steps:
            inputs = tuple(values[n] for n in step.inputs)
            if step.operation is None:
                result = inputs[0].flatten(1)
            else:
                args = inputs if isinstance(step.operation, Add) else inputs[0]
                try:
                    result = step.operation(args, Site(step.name, samples), step.certified)
                except RuntimeError as exc:
                    raise IntegerExecutionError(
                        "unsupported", step.name, "checked_cpu_operator",
                        operands={"reason": str(exc)},
                    ) from exc
            values[step.edge.slot] = result
            if capture is not None:
                capture[step.edge.slot] = result
        return values[self.output_edge.slot]
