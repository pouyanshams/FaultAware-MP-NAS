"""Generic FP32 training with safe-boundary, mid-epoch resume.

No reference architecture or real dataset is defined in this module.
"""

import copy
import math
import signal
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from filelock import FileLock
from torch.utils.data import DataLoader, Dataset

from ..config import config_hash, scientific_hash, selected_seeds, validate_config
from ..evaluation.once import evaluate_test_once
from ..tracking.events import EventLogger
from ..tracking.parquet import ParquetTracker
from ..utils.io import canonical_json, write_json
from ..utils.precision import (
    configure_fp32,
    fp32_context,
    require_fp32_model,
    require_fp32_tensor,
    resolve_device,
)
from ..utils.provenance import code_info, environment_info
from ..utils.seeds import capture_rng, restore_rng
from .checkpoint import CheckpointTimer, load_checkpoint, save_checkpoint
from .optim import build_loss, build_optimizer, build_scheduler
from .sampler import ResumableBatchSampler


@dataclass
class Components:
    model: torch.nn.Module
    train_dataset: Dataset
    evaluate: Callable  # evaluate(model, split: 'validation'|'test') -> score in [0,1]
    split_sha256: str
    preprocess_sha256: str
    class_counts: list | None = None


class TrainingSession:
    def __init__(
        self,
        config,
        components,
        *,
        repo_root,
        output_root,
        seed,
        seed_protocol="five",
        device="cpu",
        resume=None,
        tracker=None,
        is_synthetic=False,
        smoke_epochs=2,
        diagnostic_epochs=None,
        clock=time.monotonic,
        progress=None,
    ):
        self.config = copy.deepcopy(validate_config(config))
        selected_seeds(seed_protocol, seed)
        configure_fp32()
        self.device = resolve_device(device)
        self.components = components
        self.model = components.model.to(self.device)
        require_fp32_model(self.model)
        self.optimizer = build_optimizer(self.model, self.config)
        self.scheduler = build_scheduler(self.optimizer, self.config)
        self.loss_fn = build_loss(self.config, components.class_counts).to(self.device)
        self.sampler = ResumableBatchSampler(
            len(components.train_dataset), self.config["training"]["batch_size"], seed
        )
        # A private generator prevents DataLoader iterator creation from changing
        # global dropout/augmentation RNG state when resuming mid-epoch.
        self.loader_generator = torch.Generator().manual_seed(seed)
        self.loader = DataLoader(
            components.train_dataset,
            batch_sampler=self.sampler,
            num_workers=0,
            generator=self.loader_generator,
        )
        self.repo_root, self.output_root = Path(repo_root), Path(output_root)
        self.clock = clock
        self.progress = progress
        self.timer = CheckpointTimer(
            self.config["checkpoint"]["interval_seconds"], clock
        )
        self.environment = environment_info(self.device)
        self.code = code_info(repo_root)
        self.max_epochs = (
            smoke_epochs if is_synthetic else self.config["training"]["epochs"]
        )
        if diagnostic_epochs is not None:
            if type(diagnostic_epochs) is not int or not 1 <= diagnostic_epochs <= self.max_epochs:
                raise ValueError('Diagnostic epoch budget must be positive and within the frozen recipe')
            self.max_epochs = diagnostic_epochs
        if self.max_epochs < 1:
            raise ValueError("Epoch budget must be positive")
        self.identity = {
            "seed": seed,
            "seed_protocol": seed_protocol,
            "config_sha256": config_hash(self.config),
            "scientific_sha256": scientific_hash(self.config),
            "is_synthetic": is_synthetic,
            "effective_epochs": self.max_epochs,
            "device": str(self.device),
            "environment_id": self.environment["environment_id"],
            **self.code,
            "split_sha256": components.split_sha256,
            "preprocess_sha256": components.preprocess_sha256,
        }
        if not components.split_sha256 or not components.preprocess_sha256:
            raise ValueError("Components must provide split/preprocessing fingerprints")
        if diagnostic_epochs is not None:
            self.identity['diagnostic'] = True
        self.state = {
            "epoch": 0,
            "global_step": 0,
            "best_metric": None,
            "best_epoch": None,
            "train_seconds": 0.0,
            "status": "running",
            "test_metric": None,
        }
        self.resume_payload = load_checkpoint(resume) if resume else None
        self.run_id = (
            self.resume_payload["run_id"]
            if resume
            else f"{config['model']['id']}-s{seed}-{uuid.uuid4().hex[:12]}"
        )
        self.run_dir = self.output_root / "checkpoints" / self.run_id
        self.last_path, self.best_path = (
            self.run_dir / "last.pt",
            self.run_dir / "best.pt",
        )
        if resume:
            if self.resume_payload["identity"] != self.identity:
                raise ValueError(
                    "Resume identity mismatch: configuration, seed protocol, device, code, dataset, or environment changed"
                )
            if Path(resume).resolve() != self.last_path.resolve():
                raise ValueError(
                    "Resume must use this run's last.pt at the original output root"
                )
            self._restore(self.resume_payload)
        self.tracker = (
            tracker
            if tracker is not None
            else ParquetTracker(self.output_root / "results" / "experiments.parquet")
        )
        self.stop_requested = False
        self.logger = None

    def _restore(self, payload):
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scheduler.load_state_dict(payload["scheduler"])
        self.sampler.load_state_dict(payload["sampler"])
        self.loader_generator.set_state(payload["loader_rng"].cpu())
        self.state = payload["state"]
        if self.state["epoch"] != self.sampler.epoch:
            raise ValueError("Checkpoint epoch and sampler epoch disagree")
        restore_rng(payload["rng"], self.device)

    def _record(self):
        return {
            "run_id": self.run_id,
            "status": self.state["status"],
            "is_synthetic": self.identity["is_synthetic"],
            "protocol_version": self.config["protocol_version"],
            "seed_protocol": self.identity["seed_protocol"],
            "model_id": self.config["model"]["id"],
            "dataset_version": self.config["dataset"]["version"],
            "metric_name": self.config["evaluation"]["metric"],
            "gpu_model": self.environment["gpu_model"]
            if self.device.type in ("cuda", "mps")
            else None,
            "config_sha256": self.identity["scientific_sha256"],
            "split_sha256": self.identity["split_sha256"],
            "preprocess_sha256": self.identity["preprocess_sha256"],
            "git_sha": self.code["git_sha"],
            "source_sha256": self.code["source_sha256"],
            "environment_id": self.environment["environment_id"],
            "device": str(self.device),
            "seed": self.identity["seed"],
            "best_epoch": self.state["best_epoch"],
            "validation_metric": self.state["best_metric"],
            "test_metric": self.state["test_metric"],
            "train_seconds": self.state["train_seconds"],
            "metadata_json": canonical_json(
                {
                    "config": self.config,
                    "identity": self.identity,
                    "environment": self.environment,
                }
            ),
        }

    def _save(self, path):
        self.state["train_seconds"] = self.elapsed_before + self.clock() - self.started
        save_checkpoint(
            path,
            {
                "run_id": self.run_id,
                "identity": self.identity,
                "config": self.config,
                "git_sha": self.code["git_sha"],
                "state": self.state,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "sampler": self.sampler.state_dict(),
                "loader_rng": self.loader_generator.get_state(),
                "rng": capture_rng(self.device),
            },
        )

    def _evaluate(self, split):
        self.model.eval()
        try:
            with torch.no_grad(), fp32_context(self.device):
                value = float(self.components.evaluate(self.model, split))
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Evaluation metric must be finite and in [0,1]")
            return value
        finally:
            self.model.train()

    def _pause(self):
        self.state["status"] = "paused"
        self._save(self.last_path)
        record = self._record()
        self.tracker.upsert(record)
        self.logger.emit("paused", step=self.state["global_step"])
        return record

    def run(self, *, stop_after_steps=None, install_signal_handlers=True):
        if stop_after_steps is not None and not (self.identity["is_synthetic"] or self.identity.get('diagnostic')):
            raise ValueError(
                "Artificial step limits are restricted to explicitly synthetic infrastructure tests"
            )
        if self.state["status"] == "complete":
            self.tracker.upsert(
                self._record()
            )  # Reconcile a crash after final checkpoint but before tracking.
            return self._record()  # A completed run never evaluates test again.
        self.run_dir.mkdir(parents=True, exist_ok=self.resume_payload is not None)
        with FileLock(str(self.run_dir / "session.lock"), timeout=0):
            return self._run_locked(stop_after_steps, install_signal_handlers)

    def _run_locked(self, stop_after_steps, install_signal_handlers):
        self.logger = EventLogger(
            self.output_root / "logs" / self.run_id / "events.jsonl", self.run_id, self.progress
        )
        self.elapsed_before = self.state["train_seconds"]
        self.started = self.clock()
        self.state["status"] = "running"
        previous_handlers = {}
        take_silence_draws = getattr(self.components.train_dataset, "take_silence_provenance", None)
        if take_silence_draws is not None:
            take_silence_draws()
        if install_signal_handlers:
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[sig] = signal.getsignal(sig)
                signal.signal(
                    sig, lambda signum, frame: setattr(self, "stop_requested", True)
                )
        try:
            write_json(self.run_dir / "config.json", self.config)
            write_json(self.run_dir / "environment.json", self.environment)
            write_json(self.run_dir / "identity.json", self.identity)
            self.logger.emit(
                "resumed" if self.resume_payload else "started",
                is_synthetic=self.identity["is_synthetic"],
            )
            self.tracker.upsert(self._record())
            self._save(
                self.last_path
            )  # A safe recovery point even before the first update.
            resuming_epoch = bool(self.resume_payload and self.sampler.cursor)
            while self.state["epoch"] < self.max_epochs:
                self.model.train()
                if resuming_epoch:
                    # The original iterator already consumed this epoch's base seed.
                    loader_rng = self.loader_generator.get_state()
                    batches = iter(self.loader)
                    self.loader_generator.set_state(loader_rng)
                    resuming_epoch = False
                else:
                    batches = iter(self.loader)
                for features, targets in batches:
                    require_fp32_tensor(features, "features")
                    features = features.to(self.device)
                    if self.config["training"]["loss"]["name"] == "mse":
                        targets = features
                    else:
                        if targets.dtype != torch.int64:
                            raise TypeError("Classification targets must be int64")
                        targets = targets.to(self.device)
                    self.optimizer.zero_grad(set_to_none=True)
                    with fp32_context(self.device):
                        outputs = self.model(features)
                        require_fp32_tensor(outputs, "outputs")
                        loss = self.loss_fn(outputs, targets)
                    require_fp32_tensor(loss, "loss")
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite training loss")
                    loss.backward()
                    for parameter in self.model.parameters():
                        if parameter.grad is not None:
                            require_fp32_tensor(parameter.grad, "gradient")
                            if not torch.isfinite(parameter.grad).all():
                                raise FloatingPointError("Non-finite gradient")
                    self.optimizer.step()
                    require_fp32_model(self.model)
                    self.sampler.commit()
                    self.state["global_step"] += 1
                    step_details = {}
                    if take_silence_draws is not None:
                        silence = take_silence_draws()
                        if silence:
                            step_details["silence_provenance"] = silence
                    self.logger.emit(
                        "step",
                        epoch=self.state["epoch"],
                        step=self.state["global_step"],
                        loss=float(loss.detach()),
                        **step_details,
                    )
                    if self.timer.due():
                        self._save(self.last_path)
                        self.timer.reset()
                        self.logger.emit(
                            "periodic_checkpoint", step=self.state["global_step"]
                        )
                    if self.stop_requested or (
                        stop_after_steps is not None
                        and self.state["global_step"] >= stop_after_steps
                    ):
                        return self._pause()
                metric = self._evaluate("validation")
                improved = (
                    self.state["best_metric"] is None
                    or metric > self.state["best_metric"]
                )
                if improved:
                    self.state["best_metric"], self.state["best_epoch"] = (
                        metric,
                        self.state["epoch"] + 1,
                    )
                self.scheduler.step()
                self.sampler.next_epoch()
                self.state["epoch"] += 1
                if improved:
                    self._save(self.best_path)
                self._save(self.last_path)
                self.tracker.upsert(self._record())
                self.logger.emit(
                    "epoch",
                    epoch=self.state["epoch"],
                    validation_metric=metric,
                    best_metric=self.state["best_metric"],
                )
                if self.stop_requested:
                    return self._pause()
            current = copy.deepcopy(self.model.state_dict())
            best = load_checkpoint(self.best_path)
            self.model.load_state_dict(best["model"])
            try:
                test_identity = {
                    "run_id": self.run_id,
                    "best_epoch": self.state["best_epoch"],
                    "config_sha256": self.identity["config_sha256"],
                }
                self.state["test_metric"] = evaluate_test_once(
                    self.run_dir / "test_evaluation.json",
                    test_identity,
                    lambda: self._evaluate("test"),
                )
            finally:
                self.model.load_state_dict(current)
            self.state["status"] = "complete"
            self._save(self.last_path)
            self.tracker.upsert(self._record())
            self.logger.emit("complete", is_synthetic=self.identity["is_synthetic"])
            return self._record()
        except BaseException as exc:
            # Never serialize potentially half-updated model/BN/optimizer state.
            # Recovery uses the previous successfully committed safe checkpoint.
            self.state["status"] = "failed"
            self.state["train_seconds"] = (
                self.elapsed_before + self.clock() - self.started
            )
            self.tracker.upsert(self._record())
            self.logger.emit("failed", error_type=type(exc).__name__)
            raise
        finally:
            for sig, previous in previous_handlers.items():
                signal.signal(sig, previous)
            self.logger.close()
