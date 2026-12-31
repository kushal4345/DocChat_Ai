"""
===============================================================================
STRUCTURED LOGGING & LATENCY TELEMETRY
===============================================================================
Production Engineering Note:
Plain `print()` statements are useless in production because log aggregators
(Datadog, Grafana Loki, CloudWatch) need machine-parseable JSON fields such as
`request_id`, `stage`, `duration_ms`, `doc_id`, and `cache_hit`.

Here we configure `structlog` to output:
- Human-friendly colorized logs in `development`
- Single-line JSON logs in `production` / `staging`
And provide a clean `StageTimer` utility to measure per-stage RAG latencies.
===============================================================================
"""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import structlog


def configure_logging(log_level: str = "INFO", app_env: str = "development") -> None:
    """Configure both standard `logging` and `structlog` for the application."""
    level = getattr(logging, log_level.upper(), logging.INFO)

    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=level,
        force=True,
    )

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if app_env in ("production", "staging"):
        renderer: structlog.types.Processor = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=False)

    structlog.configure(
        processors=[
            *shared_processors,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a structured logger bound to the given module name."""
    return structlog.get_logger(name)


@dataclass
class TimerResult:
    """
    Holds elapsed milliseconds recorded by `measure_ms`.
    Supports reading `.duration_ms` BOTH after the `with` block exits AND
    during early returns inside the `with` block (e.g., Semantic Cache hits)!
    """

    _start: float = 0.0
    _final_ms: float | None = None

    @property
    def duration_ms(self) -> float:
        if self._final_ms is not None:
            return self._final_ms
        if self._start == 0.0:
            return 0.0
        return round((time.perf_counter() - self._start) * 1000.0, 2)


@contextmanager
def measure_ms() -> Iterator[TimerResult]:
    """
    Context manager that records elapsed wall-clock time in milliseconds.

    Usage:
        with measure_ms() as timer:
            results = await hybrid_search(...)
        print(f"Hybrid search took {timer.duration_ms:.1f} ms")
    """
    start = time.perf_counter()
    result = TimerResult(_start=start)
    try:
        yield result
    finally:
        result._final_ms = round((time.perf_counter() - start) * 1000.0, 2)
