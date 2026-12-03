"""Logging: one trace id per request, per-stage latency, token/cost estimate.

Without per-stage latency you cannot know whether the bottleneck is
retrieval, generation, or the network.
"""
from __future__ import annotations

import logging
import time
import uuid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("aspirant")


def new_trace_id() -> str:
    return uuid.uuid4().hex[:12]


class Timer:
    def __init__(self, stage: str, trace_id: str):
        self.stage = stage
        self.trace_id = trace_id
        self.start = time.monotonic()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        elapsed_ms = (time.monotonic() - self.start) * 1000
        logger.info("trace=%s stage=%s latency_ms=%.1f",
                    self.trace_id, self.stage, elapsed_ms)
