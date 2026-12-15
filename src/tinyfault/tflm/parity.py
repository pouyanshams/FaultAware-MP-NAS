"""Compare the pinned host runner's pre-reuse tensor snapshots with D2 codes."""

import copy
import hashlib
import struct
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..integer.arithmetic import Site
from .export import host_codes


HEADER = struct.Struct("<iiII")
MAX_FRAME = 16 * 1024 * 1024


def read_frame(stream):
    header = stream.read(HEADER.size)
    if len(header) != HEADER.size:
        raise ValueError("Missing or truncated TFLM trace frame")
    op, tensor, rank, size = HEADER.unpack(header)
    if not 1 <= rank <= 4 or size > MAX_FRAME:
        raise ValueError("Invalid TFLM trace frame dimensions")
    shape_bytes = stream.read(4 * rank)
    if len(shape_bytes) != 4 * rank:
        raise ValueError("Truncated TFLM trace shape")
    shape = struct.unpack("<" + "i" * rank, shape_bytes)
    dtype = np.dtype("<i4" if tensor == -1 else "i1")
    if min(shape) <= 0 or int(np.prod(shape, dtype=np.int64)) * dtype.itemsize != size:
        raise ValueError("TFLM trace byte count differs from tensor shape")
    payload = stream.read(size)
    if len(payload) != size:
        raise ValueError("Truncated TFLM trace tensor")
    return op, tensor, np.frombuffer(payload, dtype=dtype).reshape(shape)


def fixed_point_words(parameters):
    if "left_shift" in parameters:
        return np.asarray([parameters["left_shift"]] + [
            parameters[part][key][0]
            for part in ("input1", "input2", "output") for key in ("multiplier", "shift")
        ], dtype=np.int32)
    return np.asarray(parameters["multiplier"] + parameters["shift"], dtype=np.int32)


def difference(point, expected, actual, sample_id):
    """Return the first differing coordinates and total error for one frame."""
    same_shape = actual.shape == expected.shape
    if same_shape and np.array_equal(expected, actual):
        return None
    base = {"sample_id": sample_id, "layer": point["layer"], "operator": point["operator"],
            "operator_index": point["operator_index"], "tensor_index": point["tensor_index"],
            "expected_shape": list(expected.shape), "actual_shape": list(actual.shape)}
    if not same_shape:
        return {**base, "reason": "tensor_shape"}
    positions = np.argwhere(expected != actual)
    first = [tuple(index) for index in positions[:16]]
    return {
        **base, "reason": "integer_codes", "differing_elements": len(positions),
        "max_absolute_code_difference": int(np.abs(expected.astype(np.int64) - actual).max()),
        "coordinates": [list(map(int, coord)) for coord in first],
        "expected_codes": [int(expected[coord]) for coord in first],
        "actual_codes": [int(actual[coord]) for coord in first],
    }


class Comparison:
    def __init__(self, simulator, metadata, command, *, trace=True):
        self.simulator, self.metadata, self.command, self.trace = simulator, metadata, command, trace
        self.points = [p for p in metadata["trace"] if trace or p["operator_index"] < 0]
        self.counts = Counter()
        self.digests = {p["operator_index"]: hashlib.sha256() for p in self.points}
        self.steps = {s.name: s for s in simulator.steps}
        self.first_mismatch = None
        self.samples = 0
        self.parameter_frames = 0

    def _expected(self, capture):
        expected = []
        for point in self.points:
            source = point["expected"]
            value = capture[source["slot"]]
            if "pool_step" in source:
                step = self.steps[source["pool_step"]]
                # Reuse the exact D2 pool in its input lattice to compare the
                # materialized tensor before TFLM's separate QUANTIZE node.
                pool = copy.copy(step.operation)
                pool.output, pool.same_scale = pool.domain, True
                value = pool(value, Site(step.name), step.certified)
            expected.append(host_codes(value))
        return expected

    def _record(self, mismatch, point):
        if mismatch is not None:
            self.counts[point["operator_index"]] += 1
            if self.first_mismatch is None:
                self.first_mismatch = {"model": self.metadata["model"], **mismatch}

    def _sample(self, stream, expected, index, sample_id):
        for point, batch in zip(self.points, expected, strict=True):
            identity = (point["operator_index"], point["tensor_index"])
            if self.samples == 0 and "fixed_point" in point:
                op, tensor, params = read_frame(stream)
                if (op, tensor) != (identity[0], -1):
                    raise ValueError(f"Unexpected multiplier frame {(op, tensor)} for {point['layer']}")
                parameter_point = dict(point, tensor_index=-1)
                mismatch = difference(parameter_point, fixed_point_words(point["fixed_point"]), params, sample_id)
                if mismatch:
                    mismatch["reason"] = "multiplier_or_shift"
                self._record(mismatch, point)
                self.parameter_frames += 1
            op, tensor, actual = read_frame(stream)
            if (op, tensor) != identity:
                raise ValueError(f"Unexpected tensor frame {(op, tensor)} versus {identity}")
            self._record(difference(point, batch[index:index+1], actual, sample_id), point)
            self.digests[op].update(actual.tobytes())
        self.samples += 1

    @staticmethod
    def _send_batch(stream, codes):
        stream.write(codes.tobytes())
        stream.flush()

    def run(self, batches):
        """Consume (sample_ids, CPU FP32 input batch) pairs without changing observers."""
        with tempfile.TemporaryFile() as errors:
            with ThreadPoolExecutor(max_workers=1) as writer, subprocess.Popen(
                self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=errors) as proc:
                try:
                    for sample_ids, features in batches:
                        encoded = self.simulator.encode_input(features)
                        if len(sample_ids) != len(encoded):
                            raise ValueError("Input IDs differ from the encoded batch")
                        capture = {}
                        self.simulator.run(encoded, sample_ids=sample_ids, capture=capture)
                        expected = self._expected(capture)
                        # Drain the trace while sending the batch, even when
                        # either direction fills the operating system pipe.
                        sent = writer.submit(self._send_batch, proc.stdin, host_codes(encoded))
                        for index, sample_id in enumerate(sample_ids):
                            self._sample(proc.stdout, expected, index, sample_id)
                        sent.result()
                    proc.stdin.close()
                    if proc.stdout.read(1) or proc.wait() != 0:
                        raise ValueError("Unexpected trailing output or TFLM process failure")
                except (BrokenPipeError, ValueError) as exc:
                    proc.kill()
                    proc.wait()
                    errors.seek(0)
                    stderr = errors.read().decode("utf-8", errors="replace")
                    raise RuntimeError(f"{self.metadata['model']} TFLM trace failed: {exc}\n{stderr}") from exc
        if self.samples == 0:
            raise ValueError("D3 parity requires at least one input")
        return {
            "model": self.metadata["model"], "samples": self.samples,
            "bit_identical": self.first_mismatch is None,
            "first_mismatch": self.first_mismatch, "parameter_frames": self.parameter_frames,
            "tensors": [
                {"layer": p["layer"], "operator": p["operator"], "operator_index": p["operator_index"],
                 "tensor_index": p["tensor_index"], "shape": p["shape"],
                 "mismatch_count": self.counts[p["operator_index"]],
                 "observed_codes_sha256": self.digests[p["operator_index"]].hexdigest()}
                for p in self.points
            ],
        }
