"""Typed, versioned event models for agent run telemetry.

Every event carries a ``schema_version``, a timezone-aware UTC ``timestamp`` and
the ``run_id`` it belongs to. The ``event_type`` field discriminates between the
concrete models so a serialized line can be decoded back into the right class.

Decoding is strict: unknown event types, unknown fields, naive timestamps,
unsupported schema versions and out-of-range values are all rejected with an
:class:`EventValidationError` that names the offending field.
"""

import json
import logging
import re
import threading
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
MAX_RUN_ID_LENGTH = 128
_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]+$")
_ERROR_CODE_PATTERN = r"^[a-z][a-z0-9_]*$"
_REQUIRED_KEYS = ("event_type", "schema_version", "timestamp", "run_id")


class EventValidationError(ValueError):
    """Raised when an event cannot be built, serialized or decoded."""


def utc_now() -> datetime:
    """Return the current time as a timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


class StepState(str, Enum):
    """Lifecycle state of one step in an agent run."""

    running = "running"
    completed = "completed"
    failed = "failed"
    skipped = "skipped"


class _BaseEvent(BaseModel):
    """Fields shared by every telemetry event."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = SCHEMA_VERSION
    timestamp: datetime = Field(default_factory=utc_now)
    run_id: str

    @field_validator("schema_version")
    @classmethod
    def _supported_version(cls, value: int) -> int:
        if value != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {value}; this build reads {SCHEMA_VERSION}")
        return value

    @field_validator("timestamp")
    @classmethod
    def _timestamp_is_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")
        return value.astimezone(timezone.utc)

    @field_validator("run_id")
    @classmethod
    def _run_id_format(cls, value: str) -> str:
        if not value or len(value) > MAX_RUN_ID_LENGTH or not _RUN_ID_PATTERN.match(value):
            raise ValueError(
                f"run_id must be 1-{MAX_RUN_ID_LENGTH} characters from [A-Za-z0-9_.:-]"
            )
        return value


class RunStarted(_BaseEvent):
    """Emitted once when an agent run begins."""

    event_type: Literal["run_started"] = "run_started"
    goal: str = Field(min_length=1, max_length=10_000)
    workflow_name: str = Field(default="", max_length=200)
    model: str = Field(default="", max_length=200)


class RunFinished(_BaseEvent):
    """Emitted once when an agent run ends, successfully or not."""

    event_type: Literal["run_finished"] = "run_finished"
    status: Literal["completed", "failed", "cancelled"]
    duration_ms: float = Field(ge=0, allow_inf_nan=False)
    total_steps: int = Field(default=0, ge=0)
    error: str | None = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def _error_matches_status(self) -> "RunFinished":
        if self.error is not None and self.status != "failed":
            raise ValueError("error may only be set when status is 'failed'")
        return self


class StepEvent(_BaseEvent):
    """Reports a step transition inside a run."""

    event_type: Literal["step"] = "step"
    step_index: int = Field(ge=0)
    state: StepState
    tool_name: str | None = Field(default=None, max_length=128)
    message: str = Field(default="", max_length=2000)


class ToolCallEvent(_BaseEvent):
    """Records one tool invocation and its outcome."""

    event_type: Literal["tool_call"] = "tool_call"
    call_id: str = Field(min_length=1, max_length=128)
    tool_name: str = Field(min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)
    succeeded: bool | None = None
    duration_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    result_summary: str | None = Field(default=None, max_length=2000)


class ApprovalRequested(_BaseEvent):
    """A human approval gate was reached for a tool call."""

    event_type: Literal["approval_requested"] = "approval_requested"
    approval_id: str = Field(min_length=1, max_length=128)
    tool_name: str = Field(min_length=1, max_length=128)
    reason: str = Field(default="", max_length=2000)


class ApprovalDecided(_BaseEvent):
    """The human reviewer approved or rejected a pending request."""

    event_type: Literal["approval_decided"] = "approval_decided"
    approval_id: str = Field(min_length=1, max_length=128)
    tool_name: str = Field(min_length=1, max_length=128)
    approved: bool
    decided_by: str = Field(default="", max_length=200)
    note: str = Field(default="", max_length=2000)


class ErrorEvent(_BaseEvent):
    """An error observed during a run. ``code`` is a stable snake_case identifier."""

    event_type: Literal["error"] = "error"
    code: str = Field(pattern=_ERROR_CODE_PATTERN, max_length=64)
    message: str = Field(min_length=1, max_length=2000)
    recoverable: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


AgentEvent = Annotated[
    Union[
        RunStarted,
        RunFinished,
        StepEvent,
        ToolCallEvent,
        ApprovalRequested,
        ApprovalDecided,
        ErrorEvent,
    ],
    Field(discriminator="event_type"),
]

EVENT_TYPES: tuple[str, ...] = (
    "run_started",
    "run_finished",
    "step",
    "tool_call",
    "approval_requested",
    "approval_decided",
    "error",
)

_EVENT_ADAPTER: TypeAdapter[Any] = TypeAdapter(AgentEvent)


def _format_validation_error(exc: ValidationError) -> str:
    parts = []
    for item in exc.errors():
        location = ".".join(str(piece) for piece in item.get("loc", ())) or "<root>"
        parts.append(f"{location}: {item.get('msg', 'invalid value')}")
    return "; ".join(parts)


def encode_event(event: AgentEvent) -> str:
    """Serialize one event to a compact JSON object string without a newline."""
    if not isinstance(event, _BaseEvent):
        raise EventValidationError(f"not an agent event: {type(event).__name__}")
    try:
        return event.model_dump_json()
    except (TypeError, ValueError) as exc:
        raise EventValidationError(f"cannot serialize {type(event).__name__}: {exc}") from exc


def event_to_dict(event: AgentEvent) -> dict[str, Any]:
    """Return the JSON-compatible dictionary form of an event."""
    return json.loads(encode_event(event))


def decode_event(payload: str | bytes | Mapping[str, Any]) -> AgentEvent:
    """Decode a JSON string, bytes or mapping into the matching event model.

    Raises :class:`EventValidationError` for any malformed or invalid input.
    """
    if isinstance(payload, (str, bytes, bytearray)):
        try:
            data: Any = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise EventValidationError(
                f"invalid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})"
            ) from exc
    elif isinstance(payload, Mapping):
        data = dict(payload)
    else:
        raise EventValidationError(f"expected str, bytes or mapping, got {type(payload).__name__}")

    if not isinstance(data, dict):
        raise EventValidationError("event must be a JSON object")
    missing = [key for key in _REQUIRED_KEYS if key not in data]
    if missing:
        raise EventValidationError(f"missing required field(s): {', '.join(missing)}")
    event_type = data["event_type"]
    if event_type not in EVENT_TYPES:
        raise EventValidationError(
            f"unknown event_type {event_type!r}; expected one of: {', '.join(EVENT_TYPES)}"
        )
    try:
        return _EVENT_ADAPTER.validate_python(data)
    except ValidationError as exc:
        raise EventValidationError(_format_validation_error(exc)) from exc


def dumps_event_lines(events: Iterable[AgentEvent]) -> str:
    """Serialize events as JSON lines (one event per line, trailing newline)."""
    return "".join(encode_event(event) + "\n" for event in events)


def loads_event_lines(text: str) -> list[AgentEvent]:
    """Parse JSON lines, skipping blank lines and reporting the failing line number."""
    events: list[AgentEvent] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            events.append(decode_event(line))
        except EventValidationError as exc:
            raise EventValidationError(f"line {lineno}: {exc}") from exc
    return events


_FILE_LOCK = threading.Lock()


def append_events(path: str | Path, events: Iterable[AgentEvent]) -> int:
    """Append events to a JSON-lines file, creating parent directories as needed.

    Returns the number of events written. The whole batch is encoded before
    the file is touched, so a serialization error never leaves a partial batch.
    """
    payload = dumps_event_lines(events)
    if not payload:
        return 0
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with _FILE_LOCK:
        with target.open("a", encoding="utf-8") as handle:
            handle.write(payload)
    return payload.count("\n")


def read_events(path: str | Path) -> list[AgentEvent]:
    """Read and validate every event from a JSON-lines file."""
    target = Path(path)
    if not target.is_file():
        raise EventValidationError(f"event log not found: {target}")
    return loads_event_lines(target.read_text(encoding="utf-8"))


@dataclass
class RunSummary:
    """Aggregate view of the events belonging to one or more runs."""

    run_ids: set[str] = field(default_factory=set)
    event_counts: dict[str, int] = field(default_factory=dict)
    tool_calls: int = 0
    failed_tool_calls: int = 0
    approvals_requested: int = 0
    approvals_granted: int = 0
    approvals_rejected: int = 0
    errors: int = 0
    unrecoverable_errors: int = 0
    statuses: dict[str, str] = field(default_factory=dict)
    tool_usage: dict[str, int] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        """True when every run that finished reported ``completed``."""
        return bool(self.statuses) and all(status == "completed" for status in self.statuses.values())


def summarize_events(events: Iterable[AgentEvent]) -> RunSummary:
    """Fold a stream of events into a :class:`RunSummary`.

    The summary tracks the final status per run. A run without a
    ``run_finished`` event is absent from ``statuses`` rather than guessed.
    """
    summary = RunSummary()
    counts: Counter[str] = Counter()
    tools: Counter[str] = Counter()
    for event in events:
        summary.run_ids.add(event.run_id)
        counts[event.event_type] += 1
        if isinstance(event, ToolCallEvent):
            summary.tool_calls += 1
            tools[event.tool_name] += 1
            if event.succeeded is False:
                summary.failed_tool_calls += 1
        elif isinstance(event, ApprovalRequested):
            summary.approvals_requested += 1
        elif isinstance(event, ApprovalDecided):
            if event.approved:
                summary.approvals_granted += 1
            else:
                summary.approvals_rejected += 1
        elif isinstance(event, ErrorEvent):
            summary.errors += 1
            if not event.recoverable:
                summary.unrecoverable_errors += 1
        elif isinstance(event, RunFinished):
            summary.statuses[event.run_id] = event.status
    summary.event_counts = dict(sorted(counts.items()))
    summary.tool_usage = dict(sorted(tools.items()))
    return summary
