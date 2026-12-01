"""Small, local-only controls for comparisons inside a pre-profiled scheduler."""

import json
import os
from pathlib import Path
import time
from typing import NamedTuple

from vllm.logger import init_logger


logger = init_logger(__name__)


class Controls(NamedTuple):
    batch: int | None = None
    active: int | None = None
    long_chunk: int | None = None
    short_yield: int = 0
    decode_stride: int = 1


class ControlFile:
    def __init__(self, batch_limit: int, active_limit: int):
        path = os.environ.get("SITE_TP6_CONTROLS")
        self.path = Path(path) if path else None
        self.value = Controls()
        self.batch_limit = batch_limit
        self.active_limit = active_limit
        self.next_check = 0.0
        self.version = None

    def get(self) -> Controls:
        now = time.monotonic()
        if self.path is None or now < self.next_check:
            return self.value
        self.next_check = now + 0.1
        try:
            stat = self.path.stat()
            version = (stat.st_ino, stat.st_mtime_ns)
            if self.version == version:
                return self.value
            self.version = version
            if stat.st_size > 2048:
                raise ValueError("control file too large")
            data = json.loads(self.path.read_text())
            bounds = {
                "batch": (2048, self.batch_limit),
                "active": (1, self.active_limit),
                "long_chunk": (512, self.batch_limit),
                "short_yield": (0, 2048),
                "decode_stride": (1, 4),
            }
            if not isinstance(data, dict):
                raise ValueError("control JSON must be an object")
            for key, value in data.items():
                if key not in bounds or type(value) is not int:
                    raise ValueError(f"unknown control or invalid value for {key}")
                low, high = bounds[key]
                if not low <= value <= high:
                    raise ValueError(f"{key} must be in [{low}, {high}]")
            self.value = Controls(**data)
            logger.info("TP6 scheduler controls applied: %s", self.value)
        except (OSError, ValueError) as exc:
            logger.warning_once("TP6 scheduler controls unavailable: %s", exc)
        return self.value
