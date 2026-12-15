"""Serialize the D2 integer graph into a TFLite model with exact Q1 codes."""

import hashlib
import math
import runpy
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import distribution, version
from types import SimpleNamespace

import flatbuffers
import numpy as np

from ..integer.operators import Add, Affine, Pool
from . import TFLM_COMMIT


class ExportError(ValueError):
    pass


@lru_cache(maxsize=1)
def schema():
    # Use just the generated serialization bindings; no TensorFlow interpreter
    # or TensorFlow conversion/calibration pipeline is involved.
    package = distribution("tensorflow")
    path = package.locate_file("tensorflow/lite/python/schema_py_generated.py")
    metadata = {"tensorflow_schema_version": package.version, "flatbuffers_version": version("flatbuffers"),
                "schema_bindings_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return SimpleNamespace(**runpy.run_path(str(path))), metadata


def host_shape(shape):
    if len(shape) == 1:
        return [1, shape[0]]
    if len(shape) == 2:
        return [1, 1, shape[1], shape[0]]
    if len(shape) == 3:
        return [1, shape[1], shape[2], shape[0]]
    raise ExportError(f"Unsupported activation layout: {shape}")


def host_codes(codes):
    """Move D2 NCW/NCHW codes into the TFLM NHWC layout."""
    values = codes.detach().numpy()
    if values.ndim == 3:
        values = values.transpose(0, 2, 1)[:, None, :, :]
    elif values.ndim == 4:
        values = values.transpose(0, 2, 3, 1)
    elif values.ndim != 2:
        raise ExportError(f"Unsupported integer code rank: {values.ndim}")
    if values.dtype != np.int8:
        raise ExportError("D3 exports Q1 int8 activations only")
    return np.ascontiguousarray(values)


def _hw(values, fill):
    return (fill, *values) if len(values) == 1 else values


def _rq(value):
    return {"multiplier": value.multiplier.tolist(), "shift": value.shift.tolist()}


@dataclass
class Tensor:
    index: int
    shape: tuple
    domain: object


class Exporter:
    def __init__(self, simulator):
        self.sim = simulator
        self.s, self.schema_metadata = schema()
        self.buffers = [self.obj("Buffer")]
        self.tensors, self.operators, self.opcodes, self.trace = [], [], [], []
        self.codes = {}
        if simulator.certification["status"] != "certified":
            raise ExportError("D3 requires a certified clean integer graph")
        if any(d.bits != 8 for d in simulator.domains.values()):
            raise ExportError("D3 requires A8 at every activation boundary")

    def obj(self, table, **fields):
        value = getattr(self.s, table + "T")()
        for key, field in fields.items():
            if not hasattr(value, key):
                raise ExportError(f"TensorFlow Lite schema does not define {table}.{key}")
            setattr(value, key, field)
        return value

    def tensor(self, name, shape, kind, scales, zeros, axis=0, data=None):
        buffer = 0
        if data is not None:
            buffer = len(self.buffers)
            self.buffers.append(self.obj("Buffer", data=np.frombuffer(data, dtype=np.uint8)))
        quantization = self.obj("QuantizationParameters", scale=scales, zeroPoint=zeros,
                                quantizedDimension=axis) if scales is not None else None
        index = len(self.tensors)
        self.tensors.append(self.obj("Tensor", name=name, shape=list(shape), type=kind,
                                     buffer=buffer, quantization=quantization, hasRank=True))
        return index

    def activation(self, name, shape, domain):
        return Tensor(self.tensor(name, host_shape(shape), self.s.TensorType.INT8,
                                  [domain.scale], [domain.zero]), shape, domain)

    def point(self, layer, opcode, op, target, expected):
        self.trace.append(dict(layer=layer, operator=opcode, operator_index=op, tensor_index=target.index,
                               shape=host_shape(target.shape), expected=expected))

    def op(self, layer, opcode, version, inputs, target, options, expected, fixed_point=None):
        key = (opcode, version)
        if key not in self.codes:
            builtin = getattr(self.s.BuiltinOperator, opcode)
            self.codes[key] = len(self.opcodes)
            self.opcodes.append(self.obj("OperatorCode", builtinCode=builtin,
                                         deprecatedBuiltinCode=min(builtin, 127), version=version))
        code = getattr(self.s.BuiltinOptions, options.__class__.__name__.removesuffix("T"))
        self.point(layer, opcode, len(self.operators), target, expected)
        if fixed_point is not None:
            self.trace[-1]["fixed_point"] = fixed_point
        self.operators.append(self.obj("Operator", opcodeIndex=self.codes[key], inputs=inputs,
                                       outputs=[target.index], builtinOptionsType=code, builtinOptions=options))

    def fused(self, domain):
        return self.s.ActivationFunctionType.RELU if domain.relu else self.s.ActivationFunctionType.NONE

    def affine(self, step, source, out):
        op = step.operation
        bits, scales, _, _, _, _ = self.sim._coefficients[step.name]
        if bits != 8:
            raise ExportError(f"{step.name}: Q1 export requires W8")
        w = op.weights.numpy().astype(np.int8)
        cin, cout = source.shape[0], out.shape[0]
        domain = self.fused(out.domain)
        axis = 0
        if op.geometry is None:
            opcode = "FULLY_CONNECTED"
            version = 12  # Per-output-channel quantized dense weights.
            opts = self.obj("FullyConnectedOptions", fusedActivationFunction=domain)
        else:
            geom = op.geometry
            kh, kw = _hw(geom.kernel, 1)
            sh, sw = _hw(geom.stride, 1)
            dh, dw = _hw(geom.dilation, 1)
            # The frozen 1D networks use odd kernels, stride 1, and symmetric
            # same padding. Represent the temporal axis as NHWC width.
            same_pads = []
            for size, kernel, stride, dilation, produced in zip(
                geom.spatial, geom.kernel, geom.stride, geom.dilation, geom.output, strict=True,
            ):
                expected = (size + stride - 1) // stride
                if expected != produced:
                    same_pads.append(None)
                    continue
                total = max((produced - 1) * stride + 1 + (kernel - 1) * dilation - size, 0)
                same_pads.append((total // 2, total - total // 2))
            if tuple(same_pads) == geom.pads:
                padding = self.s.Padding.SAME
            elif all(pair == (0, 0) for pair in geom.pads):
                padding = self.s.Padding.VALID
            else:
                raise ExportError(f"{step.name}: padding is neither TFLM SAME nor VALID")
            options = dict(padding=padding, strideH=sh, strideW=sw, dilationHFactor=dh,
                           dilationWFactor=dw, fusedActivationFunction=domain)
            version = 3
            if op.groups == 1:
                opcode = "CONV_2D"
                w = w.reshape(cout, cin, kh, kw).transpose(0, 2, 3, 1)
                opts = self.obj("Conv2DOptions", **options)
            elif op.groups == cin and cout % cin == 0:
                opcode = "DEPTHWISE_CONV_2D"
                w = w.reshape(cout, kh, kw).transpose(1, 2, 0)[None, ...]
                axis = 3
                opts = self.obj("DepthwiseConv2DOptions", depthMultiplier=cout // cin, **options)
            else:
                raise ExportError(f"{step.name}: unsupported convolution group layout")
        weight = self.tensor(step.name + ".weights", w.shape, self.s.TensorType.INT8,
                             scales, [0] * cout, axis, w.tobytes())
        bias = self.tensor(step.name + ".bias", (cout,), self.s.TensorType.INT32,
                           [source.domain.scale * s for s in scales], [0] * cout, 0,
                           op.bias.numpy().astype("<i4").tobytes())
        self.op(step.name, opcode, version, [source.index, weight, bias], out, opts,
                {"slot": step.edge.slot}, _rq(op.requant))

    def pool(self, step, source, out):
        op = step.operation
        # TFLM int8 pooling uses the input tensor's scale and zero point.
        # D2 likewise pools on that lattice, then requantizes the pooled code.
        same = (source.domain.scale, source.domain.zero) == (out.domain.scale, out.domain.zero)
        if out.domain.relu and not same:
            raise ExportError(f"{step.name}: requantized pool followed by a fused ReLU is outside the reference graphs")
        pooled = out if same else self.activation(step.name + ".pooled", out.shape, source.domain)
        height, width = _hw(source.shape[1:], 1) if op.average else (1, op.kernel)
        stride_width = 1 if op.average else op.stride
        opts = self.obj("Pool2DOptions", padding=self.s.Padding.VALID, filterHeight=height, filterWidth=width,
                        strideH=1, strideW=stride_width, fusedActivationFunction=self.fused(pooled.domain))
        expect = {"slot": step.edge.slot} if same else {"pool_step": step.name, "slot": step.inputs[0]}
        self.op(step.name, "AVERAGE_POOL_2D" if op.average else "MAX_POOL_2D", 2,
                [source.index], pooled, opts, expect)
        if not same:
            self.op(step.name, "QUANTIZE", 1, [pooled.index], out, self.obj("QuantizeOptions"),
                    {"slot": step.edge.slot}, _rq(op.requant))

    def serialize(self, model_id):
        sim = self.sim
        input_ = self.activation(sim.input_slot, sim.input_shape, sim.domains[sim.input_slot])
        self.point("input", "INPUT", -1, input_, {"slot": sim.input_slot})
        tensors = {sim.input_slot: input_}
        for step in sim.steps:
            sources = [tensors[s] for s in step.inputs]
            source = sources[0]
            out = self.activation(step.edge.slot, step.edge.shape, step.edge.domain)
            op = step.operation
            if isinstance(op, Affine):
                self.affine(step, source, out)
            elif isinstance(op, Pool):
                self.pool(step, source, out)
            elif isinstance(op, Add):
                activation = self.obj("AddOptions", fusedActivationFunction=self.fused(out.domain))
                self.op(step.name, "ADD", 2, [s.index for s in sources], out, activation,
                        {"slot": step.edge.slot},
                        {"left_shift": op.shift, "input1": _rq(op.left_rescale),
                         "input2": _rq(op.right_rescale), "output": _rq(op.requant)})
            elif op is None:
                if math.prod(source.shape[1:]) != 1:
                    raise ExportError(f"{step.name}: flatten would reorder channel/spatial elements in NHWC")
                shape = host_shape(out.shape)
                opts = self.obj("ReshapeOptions", newShape=shape)
                self.op(step.name, "RESHAPE", 1, [source.index], out, opts, {"slot": step.edge.slot})
            else:
                raise ExportError(f"{step.name}: unsupported D2 operator {type(op).__name__}")
            tensors[step.edge.slot] = out
        out = tensors[sim.output_edge.slot]
        self.point("output", "OUTPUT", -2, out, {"slot": sim.output_edge.slot})
        subgraph = self.obj("SubGraph", name=model_id, tensors=self.tensors, inputs=[input_.index],
                            outputs=[out.index], operators=self.operators)
        model = self.obj("Model", version=3, operatorCodes=self.opcodes, subgraphs=[subgraph],
                         description=f"TinyFault {model_id} Q1 integer export", buffers=self.buffers)
        builder = flatbuffers.Builder(0)
        builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
        payload = bytes(builder.Output())
        metadata = dict(model=model_id, tflm_commit=TFLM_COMMIT, trace=self.trace,
                        model_sha256=hashlib.sha256(payload).hexdigest(),
                        quantization_sha256=sim.quantization_sha256, **self.schema_metadata)
        return payload, metadata


def export_q1(simulator, model_id):
    return Exporter(simulator).serialize(model_id)
