"""Transactional D6 execution ledger and immutable, independently verified export."""

from contextlib import contextmanager
import fcntl
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sqlite3
import tarfile
import tempfile
import time

from m2_d6_accounting import check_attempt, reconcile_samples, sample_plan
from tinyfault.datasets.common import file_hash
from tinyfault.utils.io import canonical_json, fsync_directory


VERSION = "tinyfault-d6-ledger-v1"
SCHEMA = """
CREATE TABLE IF NOT EXISTS campaign (id TEXT PRIMARY KEY, metadata TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS trials (
    id TEXT PRIMARY KEY, mode TEXT NOT NULL, ber TEXT NOT NULL, trial_index INTEGER NOT NULL,
    UNIQUE(mode, ber, trial_index)
);
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY, trial TEXT NOT NULL REFERENCES trials(id), batch INTEGER NOT NULL,
    sample_ids TEXT NOT NULL, started REAL NOT NULL, recovered INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS attempt_batch ON attempts(trial, batch);
CREATE TABLE IF NOT EXISTS phases (
    attempt INTEGER NOT NULL REFERENCES attempts(id), phase TEXT NOT NULL,
    timestamp REAL NOT NULL, details TEXT, PRIMARY KEY(attempt, phase)
);
CREATE TABLE IF NOT EXISTS streams (
    digest BLOB PRIMARY KEY, trial TEXT NOT NULL REFERENCES trials(id), sample TEXT,
    tensor TEXT NOT NULL, initial_state TEXT NOT NULL, width INTEGER NOT NULL
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS streams_trial ON streams(trial);
CREATE TABLE IF NOT EXISTS injections (
    id BLOB PRIMARY KEY, stream BLOB NOT NULL REFERENCES streams(digest),
    entry INTEGER NOT NULL, bit INTEGER NOT NULL, UNIQUE(stream, entry, bit)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS applications (
    attempt INTEGER NOT NULL REFERENCES attempts(id), injection BLOB NOT NULL REFERENCES injections(id),
    clean INTEGER NOT NULL, altered INTEGER NOT NULL, PRIMARY KEY(attempt, injection)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS batches (
    trial TEXT NOT NULL REFERENCES trials(id), batch INTEGER NOT NULL,
    attempt INTEGER NOT NULL UNIQUE REFERENCES attempts(id), result TEXT NOT NULL,
    PRIMARY KEY(trial, batch)
);
CREATE TABLE IF NOT EXISTS outcomes (
    attempt INTEGER NOT NULL REFERENCES batches(attempt), sample TEXT NOT NULL,
    status TEXT NOT NULL, target INTEGER NOT NULL, prediction INTEGER, clean_prediction INTEGER,
    output_sha256 TEXT, PRIMARY KEY(attempt, sample)
);
CREATE TABLE IF NOT EXISTS attempt_outcomes (
    attempt INTEGER NOT NULL REFERENCES attempts(id), sample TEXT NOT NULL,
    status TEXT NOT NULL, target INTEGER NOT NULL, prediction INTEGER, clean_prediction INTEGER,
    output_sha256 TEXT, PRIMARY KEY(attempt, sample)
);
CREATE TABLE IF NOT EXISTS trial_results (
    trial TEXT PRIMARY KEY REFERENCES trials(id), result TEXT NOT NULL
);
CREATE VIEW IF NOT EXISTS injection_events AS
SELECT (SELECT id FROM campaign) AS campaign, s.trial, lower(hex(i.id)) AS injection,
       s.sample, s.tensor, i.entry, i.bit, s.width, lower(hex(s.digest)) AS rng_seed,
       s.initial_state AS rng_initial_state, i.entry * s.width + i.bit AS rng_draw_index,
       a.attempt, a.clean, a.altered, b.result AS terminal_batch, o.status AS sample_status,
       o.output_sha256
FROM injections i JOIN streams s ON s.digest = i.stream
LEFT JOIN applications a ON a.injection = i.id
LEFT JOIN batches b ON b.attempt = a.attempt
LEFT JOIN outcomes o ON o.attempt = a.attempt AND o.sample = s.sample
"""


def digest(value):
    return sha256(canonical_json(value).encode()).hexdigest()


def write_once(path, payload):
    """Publish synced bytes, or verify a previous publication of the same bytes."""
    path = Path(path)
    if path.is_file():
        if path.is_symlink() or path.read_bytes() != payload:
            raise ValueError(f"Existing D6 artifact differs: {path}")
        return
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, path)
        fsync_directory(path.parent)
    finally:
        Path(tmp).unlink(missing_ok=True)


def write_json_once(path, value):
    write_once(path, (canonical_json(value) + "\n").encode())


@contextmanager
def campaign_lock(path, resume):
    path = Path(path)
    if not resume:
        path.mkdir(parents=True, exist_ok=False)
        fsync_directory(path.parent)
    elif not path.is_dir() or not (path / ".writer.lock").is_file():
        raise ValueError("Resume requires an existing D6 output directory and its writer lock")
    with (path / ".writer.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process is writing this D6 campaign") from exc
        fsync_directory(path)
        yield


class Ledger:
    def __init__(self, path, metadata, trials):
        self.path = Path(path)
        if self.path.is_symlink():
            raise ValueError("D6 ledger must be a regular local file")
        self.campaign = digest(metadata["identity"])
        self.plan = sample_plan(metadata, metadata["validation_ids"])
        self.db = sqlite3.connect(path)
        try:
            self.db.execute("PRAGMA journal_mode=DELETE")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("PRAGMA fullfsync=ON")
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.executescript(SCHEMA)
            trial_rows = [(t.digest.hex(), t.mode, t.ber, t.trial_index) for t in trials]
            with self.db:
                current = self.db.execute("SELECT id, metadata FROM campaign").fetchall()
                if current:
                    if current != [(self.campaign, canonical_json(metadata))]:
                        raise ValueError("D6 resume metadata differs from the original campaign")
                    if set(self.db.execute("SELECT * FROM trials")) != set(trial_rows):
                        raise ValueError("D6 frozen trial identities differ on resume")
                else:
                    self.db.execute("INSERT INTO campaign VALUES (?,?)", (self.campaign, canonical_json(metadata)))
                    self.db.executemany("INSERT INTO trials VALUES (?,?,?,?)", trial_rows)
            fsync_directory(self.path.parent)
        except BaseException:
            self.db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.db.close()

    def begin(self, trial, batch, ids):
        trial_id = trial.digest.hex()
        check_attempt(self.plan, batch, ids)
        with self.db:
            prior = self.db.execute("SELECT id, sample_ids FROM attempts WHERE trial=? AND batch=?",
                                    (trial_id, batch)).fetchall()
            if self.db.execute("SELECT 1 FROM batches WHERE trial=? AND batch=?", (trial_id, batch)).fetchone():
                raise ValueError("A committed D6 batch cannot be retried")
            for attempt, previous_ids in prior:
                if json.loads(previous_ids) != list(ids):
                    raise ValueError("D6 resume changed the batch's ordered sample IDs")
                self.db.execute("INSERT OR IGNORE INTO phases VALUES (?,?,?,?)",
                                (attempt, "interrupted", time.time(), canonical_json({"reason": "no terminal batch commit"})))
            return self.db.execute("INSERT INTO attempts(trial,batch,sample_ids,started,recovered) VALUES (?,?,?,?,?)",
                                   (trial_id, batch, canonical_json(ids), time.time(), bool(prior))).lastrowid

    def phase(self, attempt, name, details=None):
        with self.db:
            self.db.execute("INSERT INTO phases VALUES (?,?,?,?)",
                            (attempt, name, time.time(), canonical_json(details) if details is not None else None))

    def record_finished_attempt(self, attempt, samples, details):
        with self.db:
            self.db.executemany("INSERT INTO attempt_outcomes VALUES (?,?,?,?,?,?,?)",
                                [(attempt, *sample) for sample in samples])
            self.db.execute("INSERT INTO phases VALUES (?,?,?,?)",
                            (attempt, "inference_finished", time.time(), canonical_json(details)))

    def finish_batch(self, trial, batch, attempt, result):
        with self.db:
            self.db.execute("INSERT INTO batches VALUES (?,?,?,?)",
                            (trial.digest.hex(), batch, attempt, canonical_json(result)))
            self.db.execute("INSERT INTO outcomes SELECT * FROM attempt_outcomes WHERE attempt=?", (attempt,))

            _, missing, _, _ = reconcile_samples(self.db, trial.digest.hex(), self.plan, batch)
            if missing:
                raise ValueError("Incomplete sample dispositions in atomic batch commit")

    def batch_results(self, trial):
        return {idx: json.loads(result) for idx, result in self.db.execute(
            "SELECT batch,result FROM batches WHERE trial=? ORDER BY batch", (trial.digest.hex(),))}

    def trial_result(self, trial):
        value = self.db.execute("SELECT result FROM trial_results WHERE trial=?", (trial.digest.hex(),)).fetchone()
        if value:
            self.require_dispositions(trial.digest.hex())
        return json.loads(value[0]) if value else None

    def require_dispositions(self, key):
        _, missing, _, _ = reconcile_samples(self.db, key, self.plan)
        if missing:
            raise ValueError(f"Cannot finalize {key}: {len(missing)} unresolved planned samples")

    def finish_trial(self, trial, row):
        with self.db:
            self.require_dispositions(trial.digest.hex())
            self.db.execute("INSERT INTO trial_results VALUES (?,?)", (trial.digest.hex(), canonical_json(row)))

    def reconcile(self, batches_per_trial):
        if self.db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("D6 ledger SQLite integrity check failed")
        if self.db.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("D6 ledger contains invalid references")
        trials = self.db.execute("""
            SELECT t.id, COUNT(b.batch), COUNT(DISTINCT b.attempt), r.trial IS NOT NULL
            FROM trials t LEFT JOIN batches b ON t.id=b.trial
            LEFT JOIN trial_results r ON t.id=r.trial GROUP BY t.id ORDER BY t.id
        """).fetchall()
        expected_batches = tuple(range(batches_per_trial))
        for trial, count, attempts, final in trials:
            self.require_dispositions(trial)
            indices = tuple(row[0] for row in self.db.execute(
                "SELECT batch FROM batches WHERE trial=? ORDER BY batch", (trial,)))
            if (count, attempts, final, indices) != (batches_per_trial, batches_per_trial, 1, expected_batches):
                raise ValueError(f"D6 terminal ledger is incomplete for {trial}")
        bad = self.db.execute("""
            SELECT 1 FROM batches b JOIN attempts a ON b.attempt=a.id
            WHERE b.trial!=a.trial OR b.batch!=a.batch OR json_array_length(a.sample_ids) !=
                (SELECT count(*) FROM outcomes o WHERE o.attempt=b.attempt)
            LIMIT 1
        """).fetchone()
        if bad:
            raise ValueError("D6 terminal batches and sample outcomes do not reconcile")
        counts = dict(self.db.execute("SELECT status, count(*) FROM outcomes GROUP BY status"))
        return {
            "campaign_id": self.campaign, "trial_ids": [row[0] for row in trials],
            "terminal_batches": len(trials) * batches_per_trial, "outcomes": counts,
            "planned_injections": self.db.execute("SELECT count(*) FROM injections").fetchone()[0],
            "observed_applications_over_all_attempts": self.db.execute("SELECT count(*) FROM applications").fetchone()[0],
            "interrupted_attempts": self.db.execute("SELECT count(*) FROM phases WHERE phase='interrupted'").fetchone()[0],
            "recovered_batches": self.db.execute(
                "SELECT count(*) FROM batches b JOIN attempts a ON b.attempt=a.id WHERE a.recovered=1").fetchone()[0],
        }


class EventSink:
    """Write chunks of sparse bit events. Retry history stays in separate attempts."""

    def __init__(self, ledger, trial, attempt=None, chunk_size=2048):
        self.ledger = ledger
        self.trial = trial
        self.attempt = attempt
        self.trial_id = trial.digest.hex()
        self.campaign_digest = bytes.fromhex(ledger.campaign)
        self.chunk_size = chunk_size
        self.streams = {}
        self.pending_streams = []
        self.plans = []
        self.applied = []
        self.decisions = {}
        self.errors = []

    def plan(self, sample, tensor, width, entry, bit, codes=None):
        if (self.trial.mode == "FM2" and (not isinstance(sample, str) or not sample)
                or self.trial.mode == "FM3" and sample is not None):
            raise ValueError("Injection sample scope conflicts with frozen fault mode")
        key = sample, tuple(tensor)
        stream = self.streams.get(key)
        if stream is None:
            stream = self.trial.stream_digest(sample, tensor, "flip")
            self.streams[key] = stream
            state = self.trial.generator(sample, tensor, "flip").bit_generator.state
            self.pending_streams.append((stream, self.trial_id, sample, canonical_json(tensor),
                                         canonical_json(state), width))
        ident = sha256(b"tinyfault:d6:injection:v1\0" + self.campaign_digest + stream + canonical_json([entry, bit]).encode()).digest()
        self.plans.append((ident, stream, entry, bit))
        if codes is not None:
            self.applied.append((self.attempt, ident, *codes))
        if len(self.plans) >= self.chunk_size:
            self.flush()

    def __call__(self, event):
        if event["trial_sha256"] != self.trial_id:
            raise ValueError("D6 event disagrees with its frozen trial identity")
        kind = event["record_type"]
        if kind == "injection":
            self.plan(event["mask_sample_id"], event["tensor_id"], event["storage_width"], event["entry_index"],
                      event["bit_position"], (event["clean_code"], event["faulty_code"]))
        elif kind == "decision":
            sample = event["sample_id"]
            if sample in self.decisions:
                raise ValueError("Duplicate D6 decision for one sample in a batch")
            self.decisions[sample] = (event["clean_class"], event["faulty_class"], event["decision_changed"])
        elif kind == "execution_error":
            self.errors.append(event["diagnostic"])

    def flush(self):
        # Only the identical deterministic plan primary key can conflict. The second
        # UNIQUE constraint rejects a different ID for the same logical injection.
        db = self.ledger.db
        with db:
            db.executemany("INSERT INTO streams VALUES (?,?,?,?,?,?) ON CONFLICT(digest) DO NOTHING",
                           self.pending_streams)
            db.executemany("INSERT INTO injections VALUES (?,?,?,?) ON CONFLICT(id) DO NOTHING", self.plans)
            db.executemany("INSERT INTO applications VALUES (?,?,?,?)", self.applied)
        self.pending_streams.clear()
        self.plans.clear()
        self.applied.clear()


def receipt(output, filenames):
    members = {name: file_hash(output / name) for name in sorted(filenames)}
    payload = "".join(f"{hash_}  {name}\n" for name, hash_ in members.items()).encode()
    write_once(output / "SHA256SUMS.txt", payload)
    return {**members, "SHA256SUMS.txt": sha256(payload).hexdigest()}


def verify_archive(archive, members):
    found = set()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile() or member.name not in members or member.name in found:
                raise ValueError(f"Invalid D6 backup archive member: {member.name}")
            with tar.extractfile(member) as contents:
                if file_digest(contents, "sha256").hexdigest() != members[member.name]:
                    raise ValueError(f"D6 backup member SHA-256 differs: {member.name}")
            found.add(member.name)
    if found != set(members):
        raise ValueError("D6 backup has missing files")


def export_backup(output, backup_root, campaign_id, members, hook):
    """Retain closed archives, retry disposable partial archives, publish SHA last."""
    target = backup_root / campaign_id
    target.mkdir(parents=True, exist_ok=True)
    if target.resolve() != target:
        raise ValueError("D6 backup must be in its own local directory")
    with (target / ".backup.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        archive = target / "campaign.tar.gz"
        pending = target / ".campaign.tar.gz.part"
        hash_path = target / "campaign.tar.gz.sha256"
        if archive.is_symlink() or pending.is_symlink() or hash_path.is_symlink():
            raise ValueError("D6 backup artifact must be a regular local file")
        if not archive.exists():
            if hash_path.exists():
                raise ValueError("D6 backup receipt exists without its archive")
            # Only the unsealed staging file owned by this campaign is disposable.
            pending.unlink(missing_ok=True)
            with pending.open("xb") as stream:
                with tarfile.open(fileobj=stream, mode="w:gz", compresslevel=3) as tar:
                    for name in sorted(members):
                        tar.add(output / name, arcname=name, recursive=False)
                        hook("during_backup", name)
                stream.flush()
                os.fsync(stream.fileno())
            verify_archive(pending, members)
            os.link(pending, archive)
            fsync_directory(target)
        else:
            verify_archive(archive, members)
        checksum = file_hash(archive)
        write_once(hash_path, f"{checksum}  campaign.tar.gz\n".encode())
        pending.unlink(missing_ok=True)
        fsync_directory(target)
    return {"archive": str(archive), "sha256": checksum, "bytes": archive.stat().st_size}
