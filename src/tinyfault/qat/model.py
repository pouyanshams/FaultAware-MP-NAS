"""Fold the reference graph and attach D1 quantizers at tensor boundaries."""

import copy
import operator

import torch
from torch import fx, nn
from torch.nn.utils.fusion import fuse_conv_bn_eval, fuse_linear_bn_eval

from ..models.reference import SameConv2d
from .quantizers import (
    ActivationFakeQuantizer,
    WeightFakeQuantizer,
    dequantize_bias,
    quantize_bias,
    search_weight_clipping,
)


AFFINES = (nn.Conv1d, nn.Conv2d, nn.Linear)
BATCH_NORMS = (nn.BatchNorm1d, nn.BatchNorm2d)
POOLS = (nn.MaxPool1d, nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d)
QUANTIZATION_VERSION = 1


def fold_batch_norm(model):
    """Return an eval-mode copy with each adjacent affine/BatchNorm pair folded."""
    folded = copy.deepcopy(model).eval()
    for block in folded.modules():
        if not isinstance(block, nn.Sequential):
            continue
        children = tuple(block.named_children())
        for (affine_name, affine), (norm_name, norm) in zip(children, children[1:]):
            if not isinstance(norm, BATCH_NORMS) or not isinstance(affine, AFFINES):
                continue
            fuse = fuse_linear_bn_eval if isinstance(affine, nn.Linear) else fuse_conv_bn_eval
            block.set_submodule(affine_name, fuse(affine, norm))
            block.set_submodule(norm_name, nn.Identity())
    if any(isinstance(module, BATCH_NORMS) for module in folded.modules()):
        raise ValueError("QAT requires every BatchNorm to have a foldable affine predecessor")
    return folded.eval()


class _ReferenceTracer(fx.Tracer):
    def is_leaf_module(self, module, name):
        # Keep SAME_UPPER and grouped convolutions in the original module.
        return isinstance(module, SameConv2d) or super().is_leaf_module(module, name)


class QATAffine(nn.Module):
    def __init__(self, affine, bits):
        super().__init__()
        self.affine = affine
        if affine.bias is None:
            affine.register_parameter(
                "bias", nn.Parameter(affine.weight.new_zeros(affine.weight.shape[0]))
            )
        affine.bias.requires_grad_(False)
        self.weight_quantizer = WeightFakeQuantizer(affine.weight.shape[0], bits)

    def bias_codes(self, input_scale):
        return quantize_bias(self.affine.bias, input_scale, self.weight_quantizer.scale)

    def forward(self, value, input_scale):
        weight = self.weight_quantizer(self.affine.weight)
        bias = dequantize_bias(
            self.bias_codes(input_scale), input_scale, self.weight_quantizer.scale,
        )
        return torch.func.functional_call(self.affine, {"weight": weight, "bias": bias}, (value,))


def _activation_endpoint(node, modules):
    # ReLU shares its predecessor's output quantizer. Training-only dropout
    # stays in place, with one quantizer on the value the next layer consumes.
    for types in ((nn.Identity,), (nn.ReLU,), (nn.Dropout,)):
        if len(node.users) == 1:
            user = next(iter(node.users))
            if isinstance(modules.get(user), types):
                node = user
    return node


class QATModel(nn.Module):
    """A folded fake-quant graph with an explicit input scale for each affine."""

    def __init__(self, reference, weight_bits, activation_bits, *,
                 weight_overrides=None, activation_overrides=None, initialize_clipping=True):
        super().__init__()
        weight_overrides = dict(weight_overrides or {})
        activation_overrides = dict(activation_overrides or {})
        folded = fold_batch_norm(reference)
        graph = _ReferenceTracer().trace(folded)
        nodes = tuple(graph.nodes)
        modules = {
            node: folded.get_submodule(node.target) for node in nodes if node.op == "call_module"
        }
        affines = {node.target for node, module in modules.items() if isinstance(module, AFFINES)}
        sites = {}
        for node in nodes:
            if node.op == "placeholder":
                sites[node] = "input"
            elif isinstance(modules.get(node), (*AFFINES, *POOLS)) or (
                node.op == "call_function" and node.target is operator.add
            ):
                endpoint = _activation_endpoint(node, modules)
                sites[endpoint] = node.name
        if unknown := (set(weight_overrides) - affines) | (set(activation_overrides) - set(sites.values())):
            raise ValueError(f"Unknown QAT layer or activation sites: {sorted(unknown)}")

        folded.add_module("activation_quantizers", nn.ModuleDict())
        domains = {}
        self.affine_input_sites = {}
        for node in nodes:
            module = modules.get(node)
            if isinstance(module, AFFINES):
                folded.set_submodule(node.target, QATAffine(module, weight_overrides.get(node.target, weight_bits)))
                input_site = domains.get(node.args[0])
                if input_site is None:
                    raise ValueError(f"Affine {node.target} has no quantized input")
                self.affine_input_sites[node.target] = input_site
                with graph.inserting_before(node):
                    scale = graph.get_attr(f"activation_quantizers.{input_site}.scale")
                node.args = (*node.args, scale)
            if node in sites:
                name = sites[node]
                folded.activation_quantizers[name] = ActivationFakeQuantizer(
                    activation_overrides.get(name, activation_bits)
                )
                with graph.inserting_after(node):
                    quantized = graph.call_module(f"activation_quantizers.{name}")
                node.replace_all_uses_with(quantized)
                quantized.args = (node,)
                domains[quantized] = name
            elif isinstance(module, (nn.Flatten, nn.Identity)) or (
                node.op == "call_method" and node.target == "flatten"
            ):
                domains[node] = domains.get(node.args[0])
        graph.lint()
        self.network = fx.GraphModule(folded, graph)
        self.network.activation_quantizers = folded.activation_quantizers
        self.deployment_forward = None
        self.register_buffer("clipping_epoch", torch.tensor(-1, dtype=torch.int64))
        if initialize_clipping:
            self.refresh_weight_clipping(0)
        self.train(reference.training)

    @property
    def activation_quantizers(self):
        return self.network.activation_quantizers

    def get_extra_state(self):
        return {
            "version": QUANTIZATION_VERSION,
            "weight_bits": {
                name: self.network.get_submodule(name).weight_quantizer.bits
                for name in self.affine_input_sites
            },
            "activation_bits": {name: quantizer.bits for name, quantizer in self.activation_quantizers.items()},
        }

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("Checkpoint quantizer version or bit widths differ")

    @torch.no_grad()
    def refresh_weight_clipping(self, completed_epoch):
        previous = int(self.clipping_epoch)
        if completed_epoch == previous:
            return
        if completed_epoch != previous + 1:
            raise ValueError("Weight clipping must advance one completed epoch at a time")
        candidates = []
        for name in self.affine_input_sites:
            layer = self.network.get_submodule(name)
            quantizer = layer.weight_quantizer
            scales, indices = search_weight_clipping(layer.affine.weight, quantizer.bits)
            candidates.append((quantizer, scales, indices))
        for quantizer, scales, indices in candidates:
            quantizer.scale.copy_(scales)
            quantizer.grid_index.copy_(indices)
        self.clipping_epoch.fill_(completed_epoch)

    def forward(self, value):
        if self.clipping_epoch < 0:
            raise ValueError("QAT weight scales must be initialized or restored before forward")
        if self.deployment_forward is not None:
            return self.deployment_forward(self.network, value)
        return self.network(value)
