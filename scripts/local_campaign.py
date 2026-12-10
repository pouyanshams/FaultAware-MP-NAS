"""Run or resume one local five-seed Week 1 campaign and verify its backups."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import tarfile
import tempfile

from _bootstrap import ROOT
from filelock import FileLock, Timeout
from kaggle_export import safe_path
from tinyfault.config import config_hash, load_config, scientific_hash, selected_seeds, verify_sources
from tinyfault.datasets import build_dataset_bundle
from tinyfault.datasets.common import file_hash, write_dataset_manifest
from tinyfault.evaluation.aggregate import aggregate_records
from tinyfault.tracking.parquet import ParquetTracker
from tinyfault.training.checkpoint import load_checkpoint
from tinyfault.training.engine import TrainingSession
from tinyfault.training.reference import reference_components
from tinyfault.training.sampler import ResumableBatchSampler
from tinyfault.utils.io import atomic_write, write_json
from tinyfault.utils.precision import configure_fp32, resolve_device
from tinyfault.utils.provenance import code_info, environment_info
from tinyfault.utils.seeds import seed_everything
import torch

CAMPAIGNS = {
    "m3": ("m3_autoencoder", "m3-toycar-cpu", "cpu"),
    "m4": ("m4_har_cnn", "m4-uci-har-mps", "mps"),
    "m5": ("m5_mitbih_cnn", "m5-mitbih-mps", "mps"),
}
PRODUCTION = ROOT / "results/production"
ARCHIVE_NAME = "seed.tar.gz"
RECEIPT_NAME = "verification.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_backup(directory):
    directory = Path(directory).resolve()
    archive, receipt = (safe_path(directory, name) for name in (ARCHIVE_NAME, RECEIPT_NAME))
    manifest = read_json(receipt)
    files = manifest["files"]
    if not files or file_hash(archive) != manifest["archive_sha256"]:
        raise ValueError(f"Backup archive checksum differs from its receipt: {directory}")
    names = set()
    with tarfile.open(archive, "r:gz") as contents:
        for member in contents:
            if not member.isfile() or member.name not in files or member.name in names:
                raise ValueError(f"Unexpected backup member: {member.name}")
            safe_path(directory, member.name)
            expected = files[member.name]
            with contents.extractfile(member) as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if member.size != expected["bytes"] or digest != expected["sha256"]:
                raise ValueError(f"Backup member checksum differs: {member.name}")
            names.add(member.name)
    if names != files.keys():
        raise ValueError(f"Backup is missing recorded files: {directory}")
    return manifest


def backup_seed(root, directory, seed, record, paths):
    files = {}
    for path in paths:
        name = path.relative_to(root).as_posix()
        file = safe_path(root, name)
        files[name] = {"sha256": file_hash(file), "bytes": file.stat().st_size}
    expected = {"format": 1, "seed": seed, "run_id": record["run_id"], "files": files}
    if directory.exists():
        verified = verify_backup(directory)
        if any(verified[key] != value for key, value in expected.items()):
            raise ValueError(f"Completed seed {seed} differs from its verified backup")
        return
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".export-", dir=directory.parent) as temp:
        staged = Path(temp) / directory.name
        staged.mkdir()
        archive = staged / ARCHIVE_NAME
        with archive.open("xb") as stream:
            with tarfile.open(fileobj=stream, mode="w:gz") as contents:
                for name in files:
                    contents.add(safe_path(root, name), arcname=name, recursive=False)
            stream.flush()
            os.fsync(stream.fileno())
        write_json(staged / RECEIPT_NAME, {**expected, "archive_sha256": file_hash(archive)})
        verify_backup(staged)
        staged.rename(directory)


class Campaign:
    def __init__(self, root, config, bundle, device, code, environment):
        root = Path(root)
        self.root = root.parent.resolve() / root.name
        self.config, self.bundle, self.device = config, bundle, device
        self.seeds = selected_seeds("five")
        epochs = config["training"]["epochs"]
        sampler = ResumableBatchSampler(len(bundle.train), config["training"]["batch_size"], self.seeds[0])
        self.steps = epochs * len(sampler)
        self.identity = {
            "seed_protocol": "five",
            "config_sha256": config_hash(config),
            "scientific_sha256": scientific_hash(config),
            "is_synthetic": False,
            "effective_epochs": epochs,
            "device": device,
            "environment_id": environment["environment_id"],
            **code,
            "split_sha256": bundle.split_sha256,
            "preprocess_sha256": bundle.preprocess_sha256,
        }
        self.plan = {
            "format": 1, "seeds": list(self.seeds), "model_id": config["model"]["id"],
            "identity": self.identity, "config": config, "environment": environment,
            "steps_per_seed": self.steps,
        }
        self.session = None
        self.stop_requested = False

    def prepare(self):
        if self.root.is_symlink():
            raise ValueError(f"Production campaign directory cannot be a symlink: {self.root}")
        plan = self.root / "campaign.json"
        dataset = self.config["dataset"]["name"]
        manifests = self.root / "manifests" / dataset
        if self.root.exists():
            if read_json(plan) != self.plan or read_json(manifests / "manifest.json") != self.bundle.manifest:
                raise ValueError("Existing campaign provenance or dataset manifest differs")
            for split, ids in self.bundle.manifest["splits"].items():
                if read_json(manifests / f"{split}.json") != ids:
                    raise ValueError(f"Existing campaign {split} split IDs differ")
            return
        with tempfile.TemporaryDirectory(prefix=".campaign-", dir=self.root.parent) as temp:
            staged = Path(temp) / self.root.name
            write_json(staged / plan.name, self.plan)
            write_dataset_manifest(self.bundle.manifest, staged / "manifests")
            staged.rename(self.root)

    def request_stop(self, *_):
        self.stop_requested = True
        if self.session is not None:
            self.session.stop_requested = True

    def progress(self, event):
        name = event["event"]
        if name == "epoch":
            metric = self.config["evaluation"]["metric"]
            print(f"{event['run_id']} epoch {event['epoch']}/{self.identity['effective_epochs']} "
                  f"validation {metric}={event['validation_metric']:.6f} best={event['best_metric']:.6f}", flush=True)
        elif name in {"started", "resumed", "periodic_checkpoint", "paused", "complete", "failed"}:
            step = f" at step {event['step']}" if "step" in event else ""
            print(f"{event['run_id']} {name}{step}", flush=True)

    def check_checkpoint(self, path, seed, run_id):
        payload = load_checkpoint(safe_path(self.root, path.relative_to(self.root).as_posix()))
        if (payload["run_id"] != run_id or payload["identity"] != {**self.identity, "seed": seed}
                or payload["git_sha"] != self.identity["git_sha"] or payload["config"] != self.config):
            raise ValueError(f"Checkpoint identity differs from campaign: {path}")
        return payload

    def verify_complete(self, seed, run, tracker):
        latest = self.check_checkpoint(run / "last.pt", seed, run.name)
        best = self.check_checkpoint(run / "best.pt", seed, run.name)
        rows = tracker.read()
        if len(rows) != 1:
            raise ValueError(f"Expected a single production Parquet record for seed {seed}")
        record = rows[0]
        state = latest["state"]
        epoch = state["best_epoch"]
        environment = self.plan["environment"]
        record_metadata = {"config": self.config, "identity": latest["identity"], "environment": environment}
        ledger = {
            "status": "complete", "metric": state["test_metric"],
            "identity": {"run_id": run.name, "best_epoch": epoch, "config_sha256": self.identity["config_sha256"]},
        }
        expected = {
            "run_id": run.name, "status": "complete", "seed": seed, "is_synthetic": False,
            "protocol_version": self.config["protocol_version"], "seed_protocol": self.identity["seed_protocol"],
            "model_id": self.plan["model_id"], "dataset_version": self.config["dataset"]["version"],
            "metric_name": self.config["evaluation"]["metric"],
            "gpu_model": environment["gpu_model"] if self.device != "cpu" else None,
            "config_sha256": self.identity["scientific_sha256"], "split_sha256": self.identity["split_sha256"],
            "preprocess_sha256": self.identity["preprocess_sha256"], "git_sha": self.identity["git_sha"],
            "source_sha256": self.identity["source_sha256"], "environment_id": self.identity["environment_id"],
            "device": self.device, "best_epoch": epoch, "validation_metric": state["best_metric"],
            "test_metric": state["test_metric"], "train_seconds": state["train_seconds"],
        }
        if (state["status"] != "complete" or state["epoch"] != self.identity["effective_epochs"]
                or state["global_step"] != self.steps or latest["sampler"]["cursor"] != 0
                or latest["sampler"]["epoch"] != state["epoch"]
                or not 1 <= epoch <= state["epoch"] or best["state"]["epoch"] != epoch
                or best["state"]["best_epoch"] != epoch or best["state"]["best_metric"] != state["best_metric"]
                or any(record[key] != value for key, value in expected.items())
                or json.loads(record["metadata_json"]) != record_metadata
                or read_json(run / "config.json") != self.config
                or read_json(run / "identity.json") != latest["identity"]
                or read_json(run / "environment.json") != environment
                or read_json(run / "test_evaluation.json") != ledger):
            raise ValueError(f"Completed seed {seed} failed checkpoint, provenance, ledger or Parquet verification")
        return record

    def train_seed(self, seed, seed_root, tracker, resume):
        seed_everything(seed)
        session = TrainingSession(
            self.config, reference_components(self.config, self.bundle), repo_root=ROOT,
            output_root=seed_root, seed=seed, device=self.device, tracker=tracker, resume=resume,
            progress=self.progress,
        )
        if session.identity != {**self.identity, "seed": seed}:
            raise ValueError("Training identity changed after campaign preflight")
        self.session = session
        try:
            if not self.stop_requested:
                return session, session.run(install_signal_handlers=False)
            return session, None
        finally:
            self.session = None

    def run_seed(self, seed, published):
        seed_name = f"seed-{seed}"
        seed_root = self.root / "seeds" / seed_name
        backup = self.root / "backups" / seed_name
        if published and not backup.is_dir():
            raise ValueError(f"Published {seed_name} is missing its verified backup: {backup}")
        tracker = ParquetTracker(seed_root / "results/experiments.parquet")
        runs = list((seed_root / "checkpoints").glob("*"))
        if len(runs) > 1 or any(not run.is_dir() for run in runs):
            raise ValueError(f"Ambiguous checkpoint directories for {seed_name}")
        run = runs[0] if runs else None
        resume = run / "last.pt" if run else None
        rows = tracker.read()
        if len(rows) > 1 or (rows and (not run or rows[0]["run_id"] != run.name or rows[0]["seed"] != seed)):
            raise ValueError(f"Unexpected per-seed records for {seed_name}")
        if run:
            if not resume.is_file():
                raise ValueError(f"Missing latest checkpoint for existing {seed_name}: {resume}")
            latest = self.check_checkpoint(resume, seed, run.name)
        else:
            if seed_root.exists() and any(seed_root.iterdir()):
                raise ValueError(f"Existing {seed_name} artifacts lack a checkpoint directory")
            latest = None
        complete = latest is not None and latest["state"]["status"] == "complete"
        if not complete and (backup.exists() or published or (rows and rows[0]["status"] == "complete")):
            raise ValueError(f"Existing completion evidence for {seed_name} conflicts with its checkpoint")
        already_complete = complete and bool(rows) and rows[0]["status"] == "complete"
        if not already_complete:
            # The engine reconciles a committed final checkpoint after an interrupted Parquet write.
            session, record = self.train_seed(seed, seed_root, tracker, resume)
            if record is None or record["status"] == "paused":
                return None
            run = session.run_dir
        record = self.verify_complete(seed, run, tracker)
        if published and published != record:
            raise ValueError(f"Published {seed_name} row differs from the verified run")
        paths = [self.root / "campaign.json", tracker.path, seed_root / "logs" / run.name / "events.jsonl"]
        paths += sorted((self.root / "manifests" / self.config["dataset"]["name"]).glob("*.json"))
        paths += [run / name for name in ("last.pt", "best.pt", "config.json", "identity.json",
                                          "environment.json", "test_evaluation.json")]
        backup_seed(self.root, backup, seed, record, paths)
        status = "skipped completed training" if already_complete else "completed training"
        print(f"{seed_name} {status}. Verified backup at {backup}", flush=True)
        return record

    def publish_summary(self, master, records):
        summary = aggregate_records(records)
        results = master.path.parent
        json_path, parquet_path = results / "summary.json", results / "summary.parquet"
        if json_path.exists() and read_json(json_path) != summary:
            raise ValueError(f"Existing JSON summary differs from verified records: {json_path}")
        if parquet_path.exists() and master.pq.read_table(parquet_path).to_pylist() != summary:
            raise ValueError(f"Existing Parquet summary differs from verified records: {parquet_path}")
        if not json_path.exists():
            write_json(json_path, summary)
        if not parquet_path.exists():
            table = master.pa.Table.from_pylist(summary)
            atomic_write(parquet_path, lambda path: master.pq.write_table(table, path, compression="zstd"))
        gate = "PASS" if summary[0]["validation_seed_std_below_0_01"] else "FAIL"
        print(f"Campaign complete. Validation sample SD < 0.01: {gate}. Summary in {results}", flush=True)

    def run(self):
        self.prepare()
        master = ParquetTracker(self.root / "results/experiments.parquet")
        existing = master.read()
        published = {row["seed"]: row for row in existing}
        if (len(existing) != len(published) or not published.keys() <= set(self.seeds)
                or any(row["status"] != "complete" for row in existing)):
            raise ValueError("Existing campaign Parquet contains unexpected records")
        pid_file = self.root / "campaign.pid"
        atomic_write(pid_file, lambda path: path.write_text(f"{os.getpid()}\n", encoding="utf-8"))
        handlers = {sig: signal.signal(sig, self.request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            records = []
            for seed in self.seeds:
                if self.stop_requested:
                    break
                record = self.run_seed(seed, published.get(seed))
                if record is None:
                    break
                if seed not in published:
                    master.upsert(record)
                records.append(record)
            if len(records) == len(self.seeds):
                self.publish_summary(master, records)
            else:
                print("Campaign paused. Run the same command to continue from verified artifacts.", flush=True)
        finally:
            for sig, previous in handlers.items():
                signal.signal(sig, previous)
            pid_file.unlink(missing_ok=True)


def load_campaign(model, raw_root):
    slug, directory, device = CAMPAIGNS[model]
    verify_sources(ROOT)
    code = code_info(ROOT)
    if (os.environ.get("TINYFAULT_GIT_SHA") or os.environ.get("TINYFAULT_GIT_DIRTY")
            or not code["git_sha"] or code["git_dirty"] is not False):
        raise ValueError("Local production requires a clean committed checkout with actual Git provenance")
    configure_fp32()
    resolve_device(device)
    torch.set_num_threads(4)
    config = load_config(ROOT / "configs" / f"{slug}.yaml")
    name = config["dataset"]["name"]
    manifest = ROOT / "manifests/phase2" / name / "manifest.json"
    print(f"Checking {model.upper()} on {device} against the canonical dataset manifest", flush=True)
    cache = PRODUCTION / "feature-cache" if model == "m3" else None
    if PRODUCTION.resolve().is_relative_to(raw_root.resolve()):
        raise ValueError("Production artifacts must remain outside the raw dataset root")
    bundle = build_dataset_bundle(config, raw_root=raw_root, processed_root=cache)
    if bundle.manifest != read_json(manifest):
        raise ValueError(f"Dataset or preprocessing differs from the canonical manifest: {manifest}")
    return Campaign(PRODUCTION / directory, config, bundle, device, code, environment_info(device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--model", choices=CAMPAIGNS, default="m4")
    run.add_argument("--data-root", type=Path, required=True)
    run.add_argument("--plan", action="store_true", help="Verify Git, native device and dataset, then exit")
    verify = commands.add_parser("verify-backup")
    verify.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "verify-backup":
            receipt = verify_backup(args.directory)
            print(json.dumps({"status": "PASS", "seed": receipt["seed"], "run_id": receipt["run_id"],
                              "archive_sha256": receipt["archive_sha256"]}, indent=2))
        elif args.plan:
            campaign = load_campaign(args.model, args.data_root)
            print(json.dumps({"status": "READY", "output_root": str(campaign.root), **campaign.plan}, indent=2))
        else:
            PRODUCTION.mkdir(parents=True, exist_ok=True)
            with FileLock(str(PRODUCTION / ".local-training.lock"), timeout=0):
                load_campaign(args.model, args.data_root).run()
    except Timeout:
        parser.exit(2, "Another local campaign already holds the production lock.\n")
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(2, f"ERROR: {error}\n")


if __name__ == "__main__":
    main()
