import json
import logging
from datetime import datetime, timezone
from pathlib import Path


class EventLogger:
    def __init__(self, path, run_id, progress=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.progress = progress
        self.logger = logging.Logger(f"tinyfault.{run_id}")
        self.handler = logging.FileHandler(path, encoding="utf-8")
        self.handler.setFormatter(logging.Formatter("%(message)s"))
        self.logger.addHandler(self.handler)
        self.logger.setLevel(logging.INFO)

    def emit(self, event, **fields):
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "event": event,
            **fields,
        }
        self.logger.info(json.dumps(payload, sort_keys=True, allow_nan=False))
        self.handler.flush()
        if self.progress is not None:
            self.progress(payload)

    def close(self):
        self.handler.close()
        self.logger.removeHandler(self.handler)
