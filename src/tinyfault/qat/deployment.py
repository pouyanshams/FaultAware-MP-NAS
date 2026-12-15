"""Deployment-correct storage boundaries with the original FP32 backward path."""

from dataclasses import dataclass

import torch
from torch import fx, nn
from torch.nn import functional as F

from ..integer.arithmetic import Site, checked_add
from ..integer.operators import Affine, Domain, Pool
from .model import QATAffine
from .quantizers import ActivationFakeQuantizer, _fake_quantize


DEPLOYMENT_FORWARD_VERSION = 1


@dataclass(frozen=True)
class DeploymentForward:
    model_id: str
    layers: frozenset[str] | None = None

    def __post_init__(self):
        if self.model_id not in ("M2", "M3", "M5"):
            raise ValueError("Deployment-aware QAT is scoped to M2, M3 and M5")

    @property
    def identity(self):
        return {"version": DEPLOYMENT_FORWARD_VERSION, "model": self.model_id,
                "layers": sorted(self.layers) if self.layers is not None else "affine_and_global_average"}

    def __call__(self, network, value):
        if value.device.type != "cpu":
            raise ValueError("The deployment-aware QAT forward requires CPU")
        if self.model_id == "M2" and network.training:
            # Preserve training dropout and the frozen observer trajectory.
            return network(value)
        interpreter = _DeploymentInterpreter(network, self)
        return interpreter.run(value)


class _DeploymentInterpreter(fx.Interpreter):
    def __init__(self, network, mode):
        super().__init__(network)
        self.mode = mode
        self.stored = {}
        self.selected = set()

    def _module(self, node):
        return self.module.get_submodule(node.target) if node.op == "call_module" else None

    def _producer(self, node):
        relu = False
        while True:
            module = self._module(node)
            dropout_is_identity = (self.mode.model_id == "M2" and isinstance(module, nn.Dropout)
                                   and not module.training)
            if not (isinstance(module, (nn.Identity, nn.ReLU)) or dropout_is_identity):
                break
            relu |= isinstance(module, nn.ReLU)
            node = node.args[0]
        return node, relu

    def _input_codes(self, node):
        if (isinstance(self._module(node), nn.Flatten)
                or (node.op == "call_method" and node.target == "flatten" and node.args[1:] == (1,))):
            domain, codes = self.stored[node.args[0]]
            return domain, codes.flatten(1)
        return self.stored[node]

    def run_node(self, node):
        quantizer = self._module(node)
        if not isinstance(quantizer, ActivationFakeQuantizer):
            if node.op == "output" and self.mode.layers is not None and self.selected != self.mode.layers:
                raise ValueError("Unknown deployment-aware storage boundary")
            return super().run_node(node)
        arguments, _ = self.fetch_args_kwargs_from_env(node)
        (fp32,) = arguments
        if quantizer.training:
            quantizer.observe(fp32)
        elif not int(quantizer.updates):
            raise ValueError("Activation observer must be initialized before evaluation")
        producer, relu = self._producer(node.args[0])
        output = Domain(quantizer.bits, float(quantizer.scale), int(quantizer.zero_point), relu)
        operator = self._module(producer)
        eligible = isinstance(operator, (QATAffine, nn.AdaptiveAvgPool1d))
        m2 = self.mode.model_id == "M2"
        if m2:
            eligible = isinstance(operator, (QATAffine, nn.AdaptiveAvgPool2d))
        if eligible and (self.mode.layers is None or producer.target in self.mode.layers):
            input_domain, inputs = self._input_codes(producer.args[0])
            with torch.no_grad():
                codes = _stored_codes(operator, input_domain, output, inputs, producer.target, m2=m2)
            self.selected.add(producer.target)
        else:
            codes = quantizer.encode(fp32)
        self.stored[node] = output, codes
        # The forward uses the stored codes. The backward follows the same
        # affine, activation and pooling operations as the original QAT graph.
        return _fake_quantize(fp32, codes, quantizer.scale, quantizer.zero_point)


def _stored_codes(operator, domain, output, inputs, name, *, m2=False):
    site = Site(name)
    shape = tuple(inputs.shape[1:])
    if domain.bits != 8 or output.bits != 8:
        raise ValueError("Deployment-aware QAT covers the frozen A8 profiles")
    if isinstance(operator, QATAffine):
        if operator.weight_quantizer.bits not in (4, 8):
            raise ValueError("Deployment-aware QAT covers W4 and W8")
        coefficients = Affine(operator, domain, output, shape, name)
        coefficients.certify(site)
        if m2:
            return coefficients(inputs, site, certified=True)
        centered = domain.center(inputs)
        layer = operator.affine
        if isinstance(layer, nn.Linear):
            total = F.linear(centered, coefficients.weights)
            bias = coefficients.bias.view(1, -1)
            acc = checked_add(total, bias, site, "bias_add").unsqueeze(-1)
        elif isinstance(layer, nn.Conv1d):
            total = F.conv1d(centered, coefficients.weights.view_as(layer.weight), stride=layer.stride,
                             padding=layer.padding, dilation=layer.dilation, groups=layer.groups)
            bias = coefficients.bias.view(1, -1, 1)
            acc = checked_add(total, bias, site, "bias_add")
        else:
            raise ValueError(f"Unsupported deployment-aware affine {type(layer).__name__}")
        return output.store(coefficients.requant.apply(acc, site), site).reshape(len(inputs), *coefficients.output_shape)

    pooling = Pool(operator, domain, output, shape, name, average=True)
    pooling.certify(site)
    if m2:
        return pooling(inputs, site, certified=True)
    total = inputs.to(torch.int32).flatten(2).sum(2, dtype=torch.int32)
    adjustment = torch.where(total > 0, pooling.count // 2, -(pooling.count // 2)).to(torch.int32)
    rounded = torch.div(checked_add(total, adjustment, site, "pool_rounding"),
                        pooling.count, rounding_mode="trunc").unsqueeze(-1)
    centered = domain.center(rounded)
    adjusted = centered if pooling.same_scale else pooling.requant.apply(centered, site)
    return output.store(adjusted, site)
