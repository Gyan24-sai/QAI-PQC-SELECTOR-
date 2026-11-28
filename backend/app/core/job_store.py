"""Lightweight thread-safe in-memory TTL stores for async QPU jobs and caches."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class JobContext:
    """Stored device constraints and submission telemetry for an async IBM QPU job."""

    job_id: str
    device_profile: dict[str, Any]
    backend_name: str
    transpiled_depth: int
    two_qubit_gate_count: int
    created_at: float = field(default_factory=time.monotonic)


class AsyncJobStore:
    """Thread-safe in-memory TTL store mapping IBM Quantum `job_id` to request context."""

    def __init__(self, ttl_seconds: float = 3600.0) -> None:
        self._ttl_seconds = float(ttl_seconds)
        self._lock = threading.RLock()
        self._jobs: dict[str, JobContext] = {}

    def _prune_expired(self, now: float) -> None:
        expired = [
            jid
            for jid, ctx in self._jobs.items()
            if (now - ctx.created_at) > self._ttl_seconds
        ]
        for jid in expired:
            del self._jobs[jid]

    def save(
        self,
        job_id: str,
        device_profile: dict[str, Any],
        backend_name: str,
        transpiled_depth: int,
        two_qubit_gate_count: int,
    ) -> JobContext:
        """Persist device constraints and compilation metadata for `job_id`."""
        now = time.monotonic()
        ctx = JobContext(
            job_id=job_id,
            device_profile=dict(device_profile),
            backend_name=backend_name,
            transpiled_depth=int(transpiled_depth),
            two_qubit_gate_count=int(two_qubit_gate_count),
            created_at=now,
        )
        with self._lock:
            self._prune_expired(now)
            self._jobs[job_id] = ctx
        return ctx

    def get(self, job_id: str) -> JobContext | None:
        """Retrieve stored job context if present and not expired."""
        now = time.monotonic()
        with self._lock:
            self._prune_expired(now)
            return self._jobs.get(job_id)

    def clear(self) -> None:
        """Remove all stored job entries."""
        with self._lock:
            self._jobs.clear()


class TTLCache:
    """Simple thread-safe TTL cache for backend discovery queries."""

    def __init__(self, ttl_seconds: float = 60.0) -> None:
        self._ttl_seconds = float(ttl_seconds)
        self._lock = threading.RLock()
        self._value: Any = None
        self._expires_at: float = 0.0

    def get(self) -> Any | None:
        """Return cached value if still valid, otherwise None."""
        now = time.monotonic()
        with self._lock:
            if self._value is not None and now < self._expires_at:
                return self._value
            return None

    def set(self, value: Any) -> None:
        """Store a value with configured TTL."""
        with self._lock:
            self._value = value
            self._expires_at = time.monotonic() + self._ttl_seconds

    def clear(self) -> None:
        """Invalidate cached value."""
        with self._lock:
            self._value = None
            self._expires_at = 0.0
