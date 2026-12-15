"""Validation-only evaluation and agreement for frozen D1 checkpoints."""

import hashlib
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import config_hash
from ..models import build_model
from ..qat.config import reference_config
from ..qat.model import QATModel
from ..training.checkpoint import load_checkpoint
from ..training.reference import classification_metric
from .graph import SIMULATOR_VERSION, IntegerSimulator


def load_validation_checkpoint(path, expected_sha256, config, bundle):
    """Open a trusted checkpoint after checking its receipt and validation identity."""
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected_sha256:
            raise ValueError("QAT checkpoint SHA-256 mismatch")
        stream.seek(0)
        payload = load_checkpoint(stream)
    identity = payload["identity"]
    expected = {
        "config_sha256": config_hash(config),
        "split_sha256": bundle.split_sha256,
        "preprocess_sha256": bundle.preprocess_sha256,
        "is_synthetic": False,
    }
    if config_hash(payload["config"]) != expected["config_sha256"] or any(
        identity.get(key) != value for key, value in expected.items()
    ):
        raise ValueError("Checkpoint configuration or dataset identity differs from this validation run")
    initial = identity.get("initial_fp32_sha256", "")
    if not isinstance(initial, str) or not re.fullmatch(r"[0-9a-f]{64}", initial):
        raise ValueError("Checkpoint lacks its Week 1 initializer SHA-256")
    model = QATModel(
        build_model(reference_config(config)), **config["qat"], initialize_clipping=False,
    )
    model.load_state_dict(payload["model"], strict=True)
    provenance = {
        "qat_checkpoint_sha256": digest,
        "initial_fp32_sha256": initial,
        "config_sha256": expected["config_sha256"],
        "split_sha256": bundle.split_sha256,
        "preprocess_sha256": bundle.preprocess_sha256,
        "source_sha256": identity.get("source_sha256"),
        "git_sha": identity.get("git_sha"),
        "seed": identity["seed"],
        "run_id": payload["run_id"],
        "epoch": payload["state"]["epoch"],
    }
    return model.eval(), provenance


def _class_scores(config, dataset, ids, infer, baseline):
    n = config["model"]["output_features"]
    matrix = np.zeros((n, n), dtype=np.int64)
    baseline_matrix = np.zeros_like(matrix)
    same, count = 0, 0
    loader = DataLoader(dataset, batch_size=config["training"]["batch_size"], shuffle=False,
                        num_workers=0, generator=torch.Generator().manual_seed(0))
    for x, target in loader:
        # argmax reports the first index on a tie. The code scale is per tensor
        # and strictly positive, so the integer argmax needs no dequantization.
        y = infer(x, ids[count:count + len(x)]).argmax(dim=1)
        matrix += np.bincount(target * n + y, minlength=n * n).reshape(n, n)
        if baseline is not None:
            logits = baseline(x)
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite QAT validation output")
            reference = logits.argmax(dim=1)
            baseline_matrix += np.bincount(target * n + reference, minlength=n * n).reshape(n, n)
            same += int((reference == y).sum())
        count += len(x)
    labels = config["evaluation"].get("labels")
    result = {"integer_metric": classification_metric(matrix, labels), "samples": count}
    if baseline is not None:
        result.update(qat_metric=classification_metric(baseline_matrix, labels),
                      prediction_agreement=same / count, identical_predictions=same)
    return result


def ranking_agreement(machine_ids, labels, reference, candidate):
    machine_ids, labels, reference, candidate = map(np.asarray, (machine_ids, labels, reference, candidate))
    rates = {}
    for machine in ("01", "02", "03", "04"):
        anomalies = (machine_ids == machine) & (labels == 1)
        normals = (machine_ids == machine) & (labels == 0)
        if not (anomalies.any() and normals.any()):
            raise ValueError(f"Machine {machine} needs both validation labels")
        # (greater, less) represents positive, negative and tied distinctly.
        ref_a, ref_n = reference[anomalies, None], reference[None, normals]
        int_a, int_n = candidate[anomalies, None], candidate[None, normals]
        equal = ((ref_a > ref_n) == (int_a > int_n)) & ((ref_a < ref_n) == (int_a < int_n))
        rates[machine] = float(equal.mean())
    return rates


def _clip_scores(dataset, ids, infer, simulator, baseline):
    from ..datasets.toycar import clip_score, machine_auc

    scores, reference = [], []
    same, windows = 0, 0
    domain = simulator.output_domain
    encode_output = None
    if baseline is not None:
        site = simulator.output_edge.storage_site.removeprefix("activation_quantizers.")
        encode_output = baseline.activation_quantizers[site].encode
    for index, clip in enumerate(ids):
        x, _ = dataset[index]
        outputs, ref = [], []
        offset = 0
        for chunk in x.split(512):
            codes = infer(chunk, [(clip, offset + i) for i in range(len(chunk))])
            outputs.append((codes.to(torch.int32) - domain.zero).float() * domain.scale)
            if baseline is not None:
                reconstruction = baseline(chunk)
                if not torch.isfinite(reconstruction).all():
                    raise ValueError("Nonfinite QAT reconstruction")
                ref_codes = encode_output(reconstruction)
                same += int(((codes.to(torch.int32) - ref_codes.to(torch.int32)).abs() <= 1).all(dim=1).sum())
                ref.append(reconstruction)
            offset += len(chunk)
        scores.append(clip_score(x.numpy(), torch.cat(outputs).numpy()))
        if baseline is not None:
            reference.append(clip_score(x.numpy(), torch.cat(ref).numpy()))
        windows += len(x)
    auc = machine_auc(dataset.machine_ids, dataset.labels, scores)
    result = {"integer_metric": auc["mean_machine_auc"], "integer_per_machine_auc": auc["per_machine_auc"],
              "samples": len(ids), "windows": windows}
    if baseline is not None:
        ref_auc = machine_auc(dataset.machine_ids, dataset.labels, reference)
        agreement = ranking_agreement(dataset.machine_ids, dataset.labels, reference, scores)
        result.update(qat_metric=ref_auc["mean_machine_auc"], qat_per_machine_auc=ref_auc["per_machine_auc"],
                      matching_windows=same, reconstruction_agreement=same / windows,
                      per_machine_ranking_agreement=agreement,
                      ranking_agreement=float(np.mean(list(agreement.values()))))
    return result


@torch.no_grad()
def evaluate_validation(config, bundle, model, *, compare=True, allow_uncertified=False):
    """Evaluate the full frozen validation split, with no test entry point."""
    simulator = IntegerSimulator(model, config["dataset"]["input_shape"])
    dataset = bundle.datasets["validation"]
    ids = bundle.manifest["splits"]["validation"]
    if not ids or len(ids) != len(dataset) or len(set(ids)) != len(ids):
        raise ValueError("Validation IDs differ from the complete validation dataset")

    def infer(x, sample_ids):
        return simulator.run(simulator.encode_input(x), sample_ids=sample_ids,
                             allow_uncertified=allow_uncertified)

    baseline = model if compare else None
    metric_name = config["evaluation"]["metric"]
    if config["model"]["id"] == "M3":
        result = _clip_scores(dataset, ids, infer, simulator, baseline)
    else:
        result = _class_scores(config, dataset, ids, infer, baseline)
    result.update(metric=metric_name, split="validation", model=config["model"]["id"],
                  certification=simulator.certification, quantizer_version=simulator.quantizer_version,
                  simulator_version=SIMULATOR_VERSION,
                  quantization_sha256=simulator.quantization_sha256,
                  split_sha256=bundle.split_sha256, preprocess_sha256=bundle.preprocess_sha256)
    if compare:
        difference = abs(result["integer_metric"] - result["qat_metric"])
        agreement_keys = ("reconstruction_agreement", "ranking_agreement") if config["model"]["id"] == "M3" else (
            "prediction_agreement",
        )
        result.update(absolute_metric_difference=difference,
                      meets_d2=difference <= 0.001 and all(result[key] >= 0.999 for key in agreement_keys))
    return result


def integer_validation_metric(config, bundle, model):
    """Validation score for future checkpoint selection."""
    return evaluate_validation(config, bundle, model, compare=False)["integer_metric"]
