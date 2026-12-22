"""Append-only, hash-chained audit log.

Each entry stores the canonical JSON text of its event, the hash of the
previous entry, and its own SHA-256 digest computed over its index, timestamp,
previous hash and event text. Changing any byte of an entry, deleting an entry,
inserting one, or reordering entries breaks the chain, and :meth:`AuditLog.verify`
reports the first index where that becomes visible.

The chain alone cannot prove the *last* entry was not replaced by someone who
also recomputed hashes. To guard against that, store :attr:`AuditLog.head_hash`
somewhere else (for example in a ticket or a signed message) and pass it to
``verify(expected_head=...)``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

logger = logging.getLogger(__name__)

GENESIS_HASH = "0" * 64


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _same(left: str, right: str) -> bool:
    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))


def _digest(index: int, timestamp: float, prev_hash: str, event_text: str) -> str:
    material = _canonical([index, timestamp, prev_hash, event_text])
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class AuditTamperError(Exception):
    """The chain does not verify. ``index`` is the first entry that fails."""

    def __init__(self, index: int | None, reason: str) -> None:
        self.index = index
        self.reason = reason
        location = "log" if index is None else f"entry {index}"
        super().__init__(f"audit log integrity check failed at {location}: {reason}")


@dataclass(frozen=True, slots=True)
class AuditEntry:
    """One link in the chain. ``event_json`` is canonical JSON text, not a live dict."""

    index: int
    timestamp: float
    event_json: str
    prev_hash: str
    hash: str

    @property
    def event(self) -> dict[str, Any]:
        """A fresh copy of the event payload."""
        decoded = json.loads(self.event_json)
        if not isinstance(decoded, dict):
            raise ValueError(f"entry {self.index} does not hold a JSON object")
        return decoded


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Outcome of :meth:`AuditLog.verify`."""

    valid: bool
    checked: int
    bad_index: int | None = None
    reason: str = ""


class AuditLog:
    """In-memory append-only log with optional JSON Lines export.

    Args:
        clock: Returns the timestamp recorded on each entry.
    """

    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._entries: list[AuditEntry] = []

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[AuditEntry]:
        return iter(tuple(self._entries))

    def __getitem__(self, index: int) -> AuditEntry:
        return self._entries[index]

    @property
    def entries(self) -> tuple[AuditEntry, ...]:
        return tuple(self._entries)

    @property
    def head_hash(self) -> str:
        """Hash of the newest entry, or the genesis hash for an empty log."""
        return self._entries[-1].hash if self._entries else GENESIS_HASH

    def append(self, event: Mapping[str, Any]) -> AuditEntry:
        """Record ``event`` and return the new entry.

        The event is copied and serialized immediately, so later changes to the
        caller's dictionary do not affect the log.

        Raises:
            TypeError: If ``event`` is not a mapping.
            ValueError: If ``event`` is not JSON-serializable (NaN and infinity included).
        """
        if not isinstance(event, Mapping):
            raise TypeError("audit event must be a mapping")
        try:
            event_json = _canonical(dict(event))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"audit event must be JSON-serializable: {exc}") from exc
        index = len(self._entries)
        timestamp = float(self._clock())
        prev_hash = self.head_hash
        entry = AuditEntry(
            index=index,
            timestamp=timestamp,
            event_json=event_json,
            prev_hash=prev_hash,
            hash=_digest(index, timestamp, prev_hash, event_json),
        )
        self._entries.append(entry)
        return entry

    def verify(self, expected_head: str | None = None) -> VerificationResult:
        """Walk the chain and report the first entry that does not check out.

        Checks, in order, for each entry: its index equals its position, its
        ``prev_hash`` equals the previous entry's hash, and its ``hash`` matches
        a recomputed digest. If ``expected_head`` is given, the newest hash must
        equal it, which catches truncation and whole-chain replacement.
        """
        previous = GENESIS_HASH
        for position, entry in enumerate(self._entries):
            if entry.index != position:
                return self._failure(position, f"entry index is {entry.index}, expected {position}; "
                                               "entries were reordered, inserted or removed")
            if not _same(entry.prev_hash, previous):
                return self._failure(position, "prev_hash does not link to the previous entry")
            expected = _digest(entry.index, entry.timestamp, entry.prev_hash, entry.event_json)
            if not _same(entry.hash, expected):
                return self._failure(position, "entry hash does not match its contents")
            previous = entry.hash
        if expected_head is not None and not _same(previous, expected_head):
            bad = len(self._entries) - 1 if self._entries else None
            return self._failure(bad, "head hash does not match the expected anchor")
        return VerificationResult(valid=True, checked=len(self._entries))

    def verify_or_raise(self, expected_head: str | None = None) -> None:
        """Like :meth:`verify`, but raise :class:`AuditTamperError` on failure."""
        result = self.verify(expected_head)
        if not result.valid:
            raise AuditTamperError(result.bad_index, result.reason)

    def export_jsonl(self, path: str | Path) -> int:
        """Write the chain as JSON Lines, replacing the file atomically. Returns the entry count."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            _canonical({
                "index": entry.index,
                "timestamp": entry.timestamp,
                "event": json.loads(entry.event_json),
                "prev_hash": entry.prev_hash,
                "hash": entry.hash,
            })
            for entry in self._entries
        ]
        fd, temp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                for line in lines:
                    handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, target)
        except BaseException:
            with suppress(OSError):
                os.unlink(temp_name)
            raise
        logger.info("exported %d audit entries to %s", len(lines), target)
        return len(lines)

    @classmethod
    def load_jsonl(cls, path: str | Path) -> AuditLog:
        """Load a file written by :meth:`export_jsonl` and verify it.

        Raises:
            ValueError: If a line is not a well-formed entry (the message names the line).
            AuditTamperError: If the loaded chain does not verify.
        """
        log = cls()
        text = Path(path).read_text(encoding="utf-8")
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            log._entries.append(_entry_from_line(line, line_number))
        log.verify_or_raise()
        return log

    @staticmethod
    def _failure(index: int | None, reason: str) -> VerificationResult:
        return VerificationResult(valid=False, checked=0, bad_index=index, reason=reason)


def _entry_from_line(line: str, line_number: int) -> AuditEntry:
    try:
        raw = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"line {line_number}: not valid JSON ({exc.msg})") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"line {line_number}: entry must be a JSON object")
    required = {"index": int, "timestamp": (int, float), "event": dict, "prev_hash": str, "hash": str}
    for key, kind in required.items():
        value = raw.get(key)
        if key not in raw or isinstance(value, bool) or not isinstance(value, kind):
            raise ValueError(f"line {line_number}: field '{key}' is missing or has the wrong type")
    return AuditEntry(
        index=raw["index"],
        timestamp=float(raw["timestamp"]),
        event_json=_canonical(raw["event"]),
        prev_hash=raw["prev_hash"],
        hash=raw["hash"],
    )
