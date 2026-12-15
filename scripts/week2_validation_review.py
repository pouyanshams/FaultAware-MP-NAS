"""Small CPU-only Week 2 diagnostics on the published validation splits.

Run from the checkout with PYTHONPATH=src. All experimental hooks are removed
before returning. No training, checkpoint writes, test split, or D6 entry point.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from tinyfault.datasets.common import file_hash, fingerprint
from tinyfault.datasets.frozen import build_frozen_bundle
from tinyfault.datasets.toycar import clip_score, frame_cache_paths, machine_auc
from tinyfault.integer import IntegerSimulator
from tinyfault.integer.arithmetic import Site
from tinyfault.integer.operators import Pool
from tinyfault.integer.validation import load_validation_checkpoint
from tinyfault.models import build_model
from tinyfault.qat.model import fold_batch_norm
from tinyfault.training.checkpoint import load_checkpoint
from tinyfault.training.reference import classification_metric
from tinyfault.utils.precision import configure_fp32


def read(path):
    return json.loads(Path(path).read_text())


ROOT = Path.cwd()
CAMPAIGN = ROOT / "results/week2-qat-production-20261211"
INVENTORY = read(CAMPAIGN / "provenance/initializer-inventory.json")
SEEDS = read("docs/week2-progress-evidence.json")["d5_seeds"]


def reference(model, seed):
    row, = [r for r in INVENTORY["runs"] if (r["model"], r["seed"]) == (model, seed)]
    assert file_hash(row["source"]) == row["fp32_best_sha256"]
    state = load_checkpoint(Path(row["source"]))
    model = build_model(state["config"])
    model.load_state_dict(state["model"])
    return model.eval(), row


def speech():
    base = ROOT / "results/week2-d5-completion-20261212.DB5EVv/m2-cpu-v13"
    receipt = read(base / "validation-receipt.json")
    path = base / "validation-features.npz"
    assert file_hash(path) == receipt["features_sha256"] == read(base / "verified-download.json")["files"][path.name]
    import gzip
    with gzip.open("manifests/week1/speech_commands/manifest.json.gz") as stream:
        manifest = json.load(stream)
    assert fingerprint(manifest["splits"]["validation"]) == receipt["validation_ids_sha256"]
    x = torch.from_numpy(np.load(path, allow_pickle=False)["x"])
    assert x.shape == (4445, 1, 49, 10) and x.dtype == torch.float32 and torch.isfinite(x).all()
    results = []
    for seed in range(5):
        original, row = reference("M2", seed)
        assert all(row[k] == receipt[k] == manifest[k] for k in ("split_sha256", "preprocess_sha256"))
        folded = fold_batch_norm(original)
        error = torch.cat([(original(b) - folded(b)).abs().amax(1) for b in x.split(100)])
        assert torch.isfinite(error).all()
        results.append(dict(seed=seed, maximum=error.max().item(), over=int((error > 1e-5).sum()),
                            worst_index=int(error.argmax())))
    return dict(feature_sha256=file_hash(path), samples=len(x), batch=100, fp32=results)


def trained(model, seed, cache):
    row, = [r for r in SEEDS if (r["model"], r["profile"], r["seed"]) == (model, "Q1", seed)]
    run = Path(row["parquet"]["path"]).parents[1]
    cfg = json.loads(read(run / "result.json")["metadata_json"])["config"]
    if model == "M3":
        # Read existing validation frames only. Any cache misses go to scratch.
        manifest = read("manifests/phase2/toycar/manifest.json")
        raw = manifest["raw_inventory"]
        old = frame_cache_paths(cfg, ROOT / "results/production/feature-cache", raw)
        new = frame_cache_paths(cfg, cache, raw)
        for key in manifest["splits"]["validation"]:
            if old[key].is_file() and not new[key].exists():
                new[key].parent.mkdir(exist_ok=True, parents=True)
                new[key].symlink_to(old[key])
    bundle = build_frozen_bundle(cfg, raw_root=ROOT.parent / "tinyfault-datasets", processed_root=cache)
    best = run / "checkpoints" / row["run_id"] / "best.pt"
    net, info = load_validation_checkpoint(best, row["best_sha256"], cfg, bundle)
    assert info["seed"] == seed and info["run_id"] == row["run_id"]
    return cfg, bundle, net, row


def toycar(cache):
    _, bundle, _, _ = trained("M3", 0, cache)
    ds = bundle.validation
    refs = [reference("M3", s)[0] for s in range(5)]
    scores = [[] for _ in refs]
    for i in range(len(ds)):
        x, _ = ds[i]
        for ref, values in zip(refs, scores):
            values.append(clip_score(x.numpy(), ref(x).numpy()))
    assert set(bundle.datasets) == {"validation"}
    return [machine_auc(ds.machine_ids, ds.labels, v) for v in scores]


def beats(cache):
    results = []
    for seed in range(5):
        cfg, bundle, net, row = trained("M5", seed, cache)
        original, _ = reference("M5", seed)
        sim = IntegerSimulator(net, cfg["dataset"]["input_shape"])
        assert not sim.violations
        columns = []
        ids = bundle.manifest["splits"]["validation"]
        offset = 0
        for x, y in DataLoader(bundle.validation, batch_size=cfg["training"]["batch_size"]):
            codes = sim.run(sim.encode_input(x), sample_ids=ids[offset:offset+len(y)])
            columns.append(torch.stack([y, original(x).argmax(1), net(x).argmax(1), codes.argmax(1)]))
            offset += len(y)
        truth, fp, qat, integer = torch.cat(columns, dim=1).numpy()
        assert set(bundle.datasets) == {"validation"} and offset == len(ids)
        record = {"seed": seed, "samples": offset, "fp32_integer_matches": int((fp == integer).sum()),
                  "legacy_integer_matches": int((qat == integer).sum())}
        for name, pred in zip(("fp32", "legacy", "integer"), (fp, qat, integer)):
            cm = np.bincount(5 * truth + pred, minlength=25).reshape(5, 5)
            denom = cm.sum(0) + cm.sum(1)
            f1 = np.divide(2 * cm.diagonal(), denom, where=denom != 0, out=np.zeros(5))
            record[name] = dict(matrix=cm.tolist(), f1=f1.tolist(), macro=classification_metric(cm, [0, 1, 2, 3]))
        assert record["integer"]["macro"] == row["validation_metric"]
        results.append(record)
    return results


def first_conv_witness(net, step, fake, stored, i):
    """Reconstruct a changed code with Python integers on identical inputs."""
    op = step.operation
    slot = step.edge.slot
    ch, pos = (fake[slot][i] != stored[slot][i]).nonzero()[0].tolist()
    layer = net.network.get_submodule(step.name)
    padding, = layer.affine.padding
    kernel, = layer.affine.kernel_size
    assert layer.affine.stride == layer.affine.dilation == (1,) and op.groups == 1
    x = fake[step.inputs[0]][i].int() - op.domain.zero
    patch = torch.nn.functional.pad(x, (padding, padding))[:, pos:pos+kernel]
    acc = sum(a*b for a, b in zip(patch.flatten().tolist(), op.weights[ch].tolist(), strict=True))
    acc += int(op.bias[ch])
    mult, shift = int(op.requant.multiplier[ch]), int(op.requant.shift[ch])
    assert acc > 0 and shift < 0
    high = (acc * mult + 2**30) // 2**31
    rounded = (high + 2**(-shift-1)) >> -shift
    direct = acc * op.domain.scale * float(layer.weight_quantizer.scale[ch]) / op.output.scale
    a, b = int(fake[slot][i, ch, pos]), int(stored[slot][i, ch, pos])
    assert int(direct + 0.5) + op.output.zero == a and rounded + op.output.zero == b
    return dict(channel=ch, position=pos, accumulator=acc, multiplier=mult, shift=shift,
                high=high, direct=direct, zero=op.output.zero, fake=a, integer=b)


def har(cache):
    cfg, bundle, net, row = trained("M4", 1, cache)
    sim = IntegerSimulator(net, cfg["dataset"]["input_shape"])
    assert not sim.violations
    ids = bundle.manifest["splits"]["validation"]
    pool, = [s for s in sim.steps if isinstance(s.operation, Pool) and s.operation.average]
    fake, cases, counts = {}, [], {}
    before = pool.inputs[0]
    handles = []

    def adjusted_mean(module, args, output):
        # Isolate signed mean rounding, leaving the floating output quantizer intact.
        d = pool.operation.domain
        total = fake[before].int().sum(2, keepdim=True)
        rounded = total.sign() * ((total.abs() + pool.operation.count // 2) // pool.operation.count)
        return (rounded - d.zero).float() * d.scale

    def capture(q, inputs, output, key):
        fake[key] = q.encode(inputs[0])

    for name, q in net.activation_quantizers.items():
        key = "activation_quantizers." + name
        handles.append(q.register_forward_hook(lambda m, a, v, k=key: capture(m, a, v, k)))
    offset = 0
    totals = np.zeros(2, dtype=int)
    for x, y in DataLoader(bundle.validation, batch_size=cfg["training"]["batch_size"]):
        samples = ids[offset:offset+len(y)]
        baseline = net(x).argmax(1)
        stored = {}
        codes = sim.run(sim.encode_input(x), sample_ids=samples, capture=stored)
        assert torch.equal(stored[sim.input_slot], fake[sim.input_slot])
        diff = {}
        for step in sim.steps:
            k = step.edge.slot
            op = step.operation
            src = fake[step.inputs[0]]
            if op is None:
                fake[k] = src.flatten(1)
                continue
            local = op(src, Site(step.name, samples), step.certified)
            own = (local != fake[k]).flatten(1).sum(1)
            propagated = (stored[k] != fake[k]).flatten(1).sum(1)
            diff[step.name] = (own, propagated)
            counts[step.name] = counts.get(step.name, 0) + int(own.sum())
        target = codes.argmax(1)
        assert torch.equal(baseline, fake[sim.output_edge.slot].argmax(1))
        changed = (baseline != target).nonzero().flatten().tolist()
        for i in changed:
            j = pool.edge.slot
            channels = (fake[j][i] != stored[j][i]).flatten().nonzero().flatten()
            sums = fake[before][i].int().sum(1)
            cases.append(dict(index=offset+i, sample_id=samples[i], truth=int(y[i]),
                              first_conv=first_conv_witness(net, sim.steps[0], fake, stored, i),
                              fake=fake[sim.output_edge.slot][i].tolist(), integer=codes[i].tolist(),
                              local_and_propagated={k: [int(a[i]), int(b[i])] for k, (a, b) in diff.items()},
                              pool_changes=[[int(c), int(sums[c]), int(fake[j][i, c, 0]),
                                             int(stored[j][i, c, 0])] for c in channels]))
        hook = net.network.get_submodule(pool.name).register_forward_hook(adjusted_mean)
        try:
            adjusted = net(x).argmax(1)
        finally:
            hook.remove()
        totals += [int((adjusted == target).sum()), int((adjusted != baseline).sum())]
        if changed:
            # Intervene on one boundary at a time in the original batch.
            # Keep all later operations on the original floating path.
            current = cases[-len(changed):]
            for case, i in zip(current, changed):
                case["signed_mean_class"] = int(adjusted[i])
                case["integer_prefix_classes"] = {}
            for step in sim.steps:
                if step.operation is None:
                    continue
                slot = step.edge.slot
                d = step.edge.domain
                replacement = (stored[slot].int() - d.zero).float() * d.scale
                handle = net.network.get_submodule(slot).register_forward_hook(
                    lambda m, a, v: replacement)
                try:
                    prediction = net(x).argmax(1)
                finally:
                    handle.remove()
                for case, i in zip(current, changed):
                    case["integer_prefix_classes"][step.name] = int(prediction[i])
        offset += len(y)
    for h in handles:
        h.remove()
    assert set(bundle.datasets) == {"validation"} and offset == len(ids)
    assert (offset-len(cases))/offset == row["d2"]["prediction_agreement"]
    return dict(samples=offset, cases=cases, local_counts=counts, pool=pool.name,
                count=pool.operation.count, domain=vars(pool.operation.domain), output=vars(pool.operation.output),
                pool_only_matches=int(totals[0]), pool_only_changes=int(totals[1]))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks are active")
    configure_fp32()
    torch.set_num_threads(1)
    output = Path(sys.argv[1])
    output.mkdir(exist_ok=True, parents=True)
    with torch.no_grad():
        for key in sys.argv[2:]:
            path = output / (key + ".json")
            if path.exists():
                raise FileExistsError(path)
            data = speech() if key == "M2" else {"M3": toycar, "M4": har, "M5": beats}[key](output / "frames")
            with path.open("x") as stream:
                json.dump(data, stream, indent=2, allow_nan=False)
            print(path, flush=True)
