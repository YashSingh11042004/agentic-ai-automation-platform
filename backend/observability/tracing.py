"""Lightweight tracing: nested spans, monotonic durations and JSON-lines export.

A :class:`Tracer` creates :class:`Span` objects. Spans are used as context
managers; while one is active it becomes the implicit parent of spans started
inside it. The active span is tracked with a :mod:`contextvars` variable, so
concurrent threads and asyncio tasks each see their own nesting.

Durations come from :func:`time.perf_counter_ns`, which is monotonic, so they are
never negative even if the wall clock is adjusted. Wall-clock start times are
recorded separately for export.
"""

import contextvars
import json
import logging
import math
import secrets
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

STATUS_UNSET = "unset"
STATUS_OK = "ok"
STATUS_ERROR = "error"

_ACTIVE_SPAN: contextvars.ContextVar["Span | None"] = contextvars.ContextVar(
    "active_span", default=None
)
_NS_PER_MS = 1_000_000


class SpanStateError(RuntimeError):
    """Raised when a span is modified in a state that does not allow it."""


def _is_scalar(value: Any) -> bool:
    if value is None or isinstance(value, (str, bool, int)):
        return True
    return isinstance(value, float) and math.isfinite(value)


def _validate_attribute(key: str, value: Any) -> Any:
    if not isinstance(key, str) or not key.strip():
        raise TypeError("span attribute keys must be non-empty strings")
    if isinstance(value, (list, tuple)):
        if not all(_is_scalar(item) for item in value):
            raise TypeError(f"attribute {key!r} lists may only contain finite scalars")
        return list(value)
    if not _is_scalar(value):
        raise TypeError(
            f"attribute {key!r} must be a str, int, bool, finite float, None or a list of those; "
            f"got {type(value).__name__}"
        )
    return value


def _iso_utc(epoch_seconds: float) -> str:
    return datetime.fromtimestamp(epoch_seconds, tz=timezone.utc).isoformat()


class Span:
    """A timed unit of work. Create spans through :meth:`Tracer.start_span`."""

    def __init__(
        self,
        tracer: "Tracer",
        name: str,
        trace_id: str,
        span_id: str,
        parent_span_id: str | None,
    ) -> None:
        self.name = name
        self.trace_id = trace_id
        self.span_id = span_id
        self.parent_span_id = parent_span_id
        self.attributes: dict[str, Any] = {}
        self.events: list[dict[str, Any]] = []
        self.status = STATUS_UNSET
        self.error_type: str | None = None
        self.error_message: str | None = None
        self._tracer = tracer
        self._start_wall = time.time()
        self._start_ns = time.perf_counter_ns()
        self._end_ns: int | None = None
        self._token: contextvars.Token | None = None
        self._lock = threading.Lock()

    @property
    def is_finished(self) -> bool:
        """True once :meth:`end` has been called."""
        return self._end_ns is not None

    @property
    def duration_ms(self) -> float | None:
        """Elapsed time in milliseconds, or ``None`` while the span is still open."""
        if self._end_ns is None:
            return None
        return (self._end_ns - self._start_ns) / _NS_PER_MS

    def _require_open(self, action: str) -> None:
        if self._end_ns is not None:
            raise SpanStateError(f"cannot {action} span {self.name!r}: it already ended")

    def set_attribute(self, key: str, value: Any) -> None:
        """Attach or replace one attribute on an open span."""
        self._require_open("set attribute on")
        cleaned = _validate_attribute(key, value)
        with self._lock:
            self.attributes[key] = cleaned

    def set_attributes(self, attributes: dict[str, Any]) -> None:
        """Attach several attributes atomically; validation happens before any is stored."""
        self._require_open("set attributes on")
        cleaned = {key: _validate_attribute(key, value) for key, value in attributes.items()}
        with self._lock:
            self.attributes.update(cleaned)

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        """Record a point-in-time event with an offset from the span start."""
        self._require_open("add event to")
        if not name:
            raise ValueError("span event names must be non-empty")
        cleaned = {key: _validate_attribute(key, value) for key, value in (attributes or {}).items()}
        offset_ms = (time.perf_counter_ns() - self._start_ns) / _NS_PER_MS
        with self._lock:
            self.events.append({"name": name, "offset_ms": round(offset_ms, 3), "attributes": cleaned})

    def set_error(self, message: str, error_type: str | None = None) -> None:
        """Mark the span as failed without an exception object."""
        self._require_open("mark as failed")
        with self._lock:
            self.status = STATUS_ERROR
            self.error_message = message
            self.error_type = error_type

    def record_exception(self, exc: BaseException) -> None:
        """Mark the span as failed and remember the exception type and message."""
        self.set_error(str(exc) or type(exc).__name__, type(exc).__name__)
        self.add_event("exception", {"type": type(exc).__name__, "message": str(exc)})

    def end(self, error: BaseException | None = None) -> None:
        """Stop the clock. Calling this again is a no-op so cleanup code can run safely."""
        with self._lock:
            if self._end_ns is not None:
                return
            if error is not None:
                self.status = STATUS_ERROR
                self.error_type = type(error).__name__
                self.error_message = str(error) or type(error).__name__
            elif self.status == STATUS_UNSET:
                self.status = STATUS_OK
            self._end_ns = time.perf_counter_ns()
        self._tracer._on_finish(self)

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible representation of a finished or open span."""
        return {
            "service": self._tracer.service_name,
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "start_time": _iso_utc(self._start_wall),
            "duration_ms": None if self.duration_ms is None else round(self.duration_ms, 3),
            "status": self.status,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "attributes": dict(self.attributes),
            "events": list(self.events),
        }

    def __enter__(self) -> "Span":
        self._token = _ACTIVE_SPAN.set(self)
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
        try:
            self.end(error=exc)
        finally:
            if self._token is not None:
                _ACTIVE_SPAN.reset(self._token)
                self._token = None
        return False


def current_span() -> Span | None:
    """Return the span active in the current context, if any."""
    return _ACTIVE_SPAN.get()


class Tracer:
    """Creates spans and keeps a bounded buffer of finished ones.

    ``max_finished`` caps memory use. When the buffer is full the oldest span
    is dropped and ``dropped_spans`` is incremented, so exports can report loss.
    """

    def __init__(self, service_name: str = "agent-platform", max_finished: int = 10_000) -> None:
        if not service_name:
            raise ValueError("service_name must be non-empty")
        if isinstance(max_finished, bool) or not isinstance(max_finished, int) or max_finished < 1:
            raise ValueError("max_finished must be a positive integer")
        self.service_name = service_name
        self._lock = threading.Lock()
        self._finished: deque[Span] = deque(maxlen=max_finished)
        self.dropped_spans = 0

    def start_span(
        self,
        name: str,
        *,
        parent: Span | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> Span:
        """Create a span.

        If ``parent`` is omitted the currently active span (if any) becomes the
        parent. Starting a child of a finished span is rejected, because the
        child would outlive the work it describes.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("span names must be non-empty strings")
        if parent is None:
            parent = _ACTIVE_SPAN.get()
        if parent is not None and parent.is_finished:
            raise SpanStateError(f"cannot start {name!r} under finished span {parent.name!r}")
        trace_id = parent.trace_id if parent is not None else secrets.token_hex(16)
        span = Span(
            self,
            name,
            trace_id,
            secrets.token_hex(8),
            parent.span_id if parent is not None else None,
        )
        if attributes:
            span.set_attributes(attributes)
        return span

    def _on_finish(self, span: Span) -> None:
        with self._lock:
            if self._finished.maxlen is not None and len(self._finished) == self._finished.maxlen:
                self.dropped_spans += 1
            self._finished.append(span)

    def finished_spans(self) -> list[Span]:
        """Finished spans in the order they ended (children before their parents)."""
        with self._lock:
            return list(self._finished)

    def children_of(self, span: Span) -> list[Span]:
        """Finished direct children of ``span``, ordered by start time."""
        children = [s for s in self.finished_spans() if s.parent_span_id == span.span_id]
        return sorted(children, key=lambda s: s._start_ns)

    def trace(self, trace_id: str) -> list[Span]:
        """All finished spans that belong to one trace."""
        return [s for s in self.finished_spans() if s.trace_id == trace_id]

    def to_jsonl(self) -> str:
        """Finished spans as JSON lines, one span per line."""
        lines = [json.dumps(span.to_dict(), sort_keys=True) for span in self.finished_spans()]
        return "".join(line + "\n" for line in lines)

    def export_jsonl(self, path: str | Path, *, append: bool = False) -> int:
        """Write finished spans to ``path`` and return how many were written.

        Spans stay in the buffer after export; call :meth:`clear` to drop them.
        """
        payload = self.to_jsonl()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a" if append else "w", encoding="utf-8") as handle:
            handle.write(payload)
        return payload.count("\n")

    def clear(self) -> None:
        """Forget finished spans and reset the drop counter."""
        with self._lock:
            self._finished.clear()
            self.dropped_spans = 0
