"""Episodic memory store with BM25 retrieval, TTL expiry and atomic JSON persistence.

Records are short text notes an agent wants to remember across runs. Each
record can carry tags and metadata and can expire after a time-to-live. Search
uses Okapi BM25 implemented here without third-party code. The clock is
injectable so expiry is testable without sleeping.

Persistence writes a complete snapshot to a temporary file in the same
directory and then calls ``os.replace``, so a crash mid-write leaves the
previous file intact.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
import time
import uuid
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
MAX_TEXT_LENGTH = 20_000
_TAG_RE = re.compile(r"^[\w.:\-]{1,64}$")
_TOKEN_RE = re.compile(r"[^\W_]+")

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "also", "am", "an", "and",
        "any", "are", "as", "at", "be", "because", "been", "before", "being", "below", "between",
        "both", "but", "by", "can", "could", "did", "do", "does", "doing", "down", "during",
        "each", "few", "for", "from", "further", "had", "has", "have", "having", "he", "her",
        "here", "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just",
        "me", "more", "most", "my", "no", "nor", "not", "now", "of", "off", "on", "once", "only",
        "or", "other", "our", "out", "over", "own", "same", "she", "should", "so", "some", "such",
        "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those",
        "through", "to", "too", "under", "until", "up", "very", "was", "we", "were", "what",
        "when", "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
        "your",
    }
)


def _stem(token: str) -> str:
    """Conservative suffix folding so 'reports' and 'report' match."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens with stopwords removed and light plural folding."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw in STOPWORDS:
            continue
        tokens.append(_stem(raw))
    return tokens


def bm25_scores(
    query_tokens: Sequence[str],
    documents: list[list[str]],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Okapi BM25 score of each document for the query.

    Repeated query terms count once. A term absent from the corpus contributes
    nothing. The IDF uses the ``log(1 + x)`` form so scores never go negative.
    """
    if k1 <= 0 or not 0.0 <= b <= 1.0:
        raise ValueError("BM25 needs k1 > 0 and 0 <= b <= 1")
    count = len(documents)
    if count == 0:
        return []
    lengths = [len(doc) for doc in documents]
    average_length = sum(lengths) / count or 1.0
    frequencies = [Counter(doc) for doc in documents]
    document_frequency: Counter[str] = Counter()
    for freq in frequencies:
        document_frequency.update(freq.keys())

    scores = [0.0] * count
    for term in dict.fromkeys(query_tokens):
        df = document_frequency.get(term, 0)
        if df == 0:
            continue
        idf = math.log(1.0 + (count - df + 0.5) / (df + 0.5))
        for index, freq in enumerate(frequencies):
            tf = freq.get(term, 0)
            if tf == 0:
                continue
            norm = k1 * (1.0 - b + b * lengths[index] / average_length)
            scores[index] += idf * tf * (k1 + 1.0) / (tf + norm)
    return scores


class MemoryStoreError(Exception):
    """The persisted file is unreadable or does not match the expected format."""


def _normalize_tags(tags: Iterable[Any]) -> tuple[str, ...]:
    if isinstance(tags, str):
        raise TypeError("tags must be an iterable of strings, not a bare string")
    result: list[str] = []
    for tag in tags:
        if not isinstance(tag, str) or not _TAG_RE.match(tag):
            raise ValueError(f"invalid tag {tag!r}: use 1-64 letters, digits, '_', '.', ':' or '-'")
        normalized = tag.lower()
        if normalized not in result:
            result.append(normalized)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    """A stored note. ``expires_at`` is an absolute clock reading, or ``None``."""

    id: str
    text: str
    created_at: float
    expires_at: float | None = None
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_expired(self, now: float) -> bool:
        return self.expires_at is not None and now >= self.expires_at

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "tags": list(self.tags),
            "metadata": self.metadata,
        }


@dataclass(frozen=True, slots=True)
class SearchHit:
    record: MemoryRecord
    score: float


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON to ``path`` via a temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(temp_name)
        raise


class EpisodicMemoryStore:
    """Keyed collection of :class:`MemoryRecord` objects with search and persistence.

    Args:
        path: JSON file to load from and save to. ``None`` keeps memory only.
        clock: Returns the current time in seconds. Used for ``created_at`` and expiry.
        default_ttl: Lifetime in seconds applied to records added without an explicit ttl.
        k1: BM25 term-frequency saturation.
        b: BM25 length normalization in ``[0, 1]``.
        autosave: Save after every mutation when a path is configured.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        clock: Callable[[], float] = time.time,
        default_ttl: float | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        autosave: bool = True,
    ) -> None:
        if default_ttl is not None and (not _is_positive_number(default_ttl)):
            raise ValueError("default_ttl must be a positive number of seconds or None")
        if k1 <= 0 or not 0.0 <= b <= 1.0:
            raise ValueError("BM25 needs k1 > 0 and 0 <= b <= 1")
        self._path = Path(path) if path is not None else None
        self._clock = clock
        self._default_ttl = float(default_ttl) if default_ttl is not None else None
        self._k1 = float(k1)
        self._b = float(b)
        self._autosave = autosave
        self._records: dict[str, MemoryRecord] = {}
        if self._path is not None and self._path.exists():
            self._load()

    @property
    def path(self) -> Path | None:
        return self._path

    def __len__(self) -> int:
        return len(self._live())

    def __contains__(self, record_id: object) -> bool:
        return self.get(record_id) is not None if isinstance(record_id, str) else False

    def add(
        self,
        text: str,
        *,
        tags: Iterable[str] = (),
        ttl: float | None = None,
        metadata: Mapping[str, Any] | None = None,
        record_id: str | None = None,
    ) -> MemoryRecord:
        """Store a new record and return it.

        Raises:
            ValueError: For empty or oversized text, a bad tag or ttl, metadata
                that is not JSON-serializable, or an id that already exists.
        """
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        clean = text.strip()
        if not clean:
            raise ValueError("text must not be empty")
        if len(clean) > MAX_TEXT_LENGTH:
            raise ValueError(f"text is longer than {MAX_TEXT_LENGTH} characters")
        effective_ttl = self._default_ttl if ttl is None else ttl
        if effective_ttl is not None and not _is_positive_number(effective_ttl):
            raise ValueError("ttl must be a positive number of seconds")
        meta = dict(metadata or {})
        try:
            json.dumps(meta, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("metadata must be JSON-serializable") from exc
        new_id = record_id if record_id is not None else uuid.uuid4().hex
        if not isinstance(new_id, str) or not new_id:
            raise ValueError("record_id must be a non-empty string")
        if self.get(new_id) is not None:
            raise ValueError(f"record '{new_id}' already exists")

        now = float(self._clock())
        record = MemoryRecord(
            id=new_id,
            text=clean,
            created_at=now,
            expires_at=now + float(effective_ttl) if effective_ttl is not None else None,
            tags=_normalize_tags(tags),
            metadata=meta,
        )
        self._records[new_id] = record
        self._after_mutation()
        return record

    def get(self, record_id: str) -> MemoryRecord | None:
        """Return the live record with ``record_id``; expired records are dropped on access."""
        record = self._records.get(record_id)
        if record is None:
            return None
        if record.is_expired(self._clock()):
            del self._records[record_id]
            self._after_mutation()
            return None
        return record

    def delete(self, record_id: str) -> bool:
        """Remove a record. Returns False when it was absent or already expired."""
        existed = self.get(record_id) is not None
        if existed:
            del self._records[record_id]
            self._after_mutation()
        return existed

    def list(self, *, tag: str | None = None) -> list[MemoryRecord]:
        """Live records, oldest first, optionally filtered by a tag."""
        records = self._live()
        if tag is not None:
            wanted = tag.lower()
            records = [record for record in records if wanted in record.tags]
        return sorted(records, key=lambda record: (record.created_at, record.id))

    def purge_expired(self) -> int:
        """Drop every expired record. Returns how many were removed."""
        now = self._clock()
        expired = [rid for rid, record in self._records.items() if record.is_expired(now)]
        for record_id in expired:
            del self._records[record_id]
        if expired:
            self._after_mutation()
        return len(expired)

    def search(
        self,
        query: str,
        *,
        k: int = 5,
        tag: str | None = None,
        min_score: float = 0.0,
    ) -> list[SearchHit]:
        """Rank live records against ``query`` with BM25.

        A query made only of stopwords returns no hits. Ties are broken by
        newer records first, then by id.
        """
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        candidates = self.list(tag=tag)
        if not candidates:
            return []
        documents = [tokenize(record.text) for record in candidates]
        scores = bm25_scores(query_tokens, documents, k1=self._k1, b=self._b)
        hits = [
            SearchHit(record=record, score=score)
            for record, score in zip(candidates, scores)
            if score > 0.0 and score > min_score
        ]
        hits.sort(key=lambda hit: (-hit.score, -hit.record.created_at, hit.record.id))
        return hits[:k]

    def save(self) -> None:
        """Write all live records to the configured path atomically."""
        if self._path is None:
            raise MemoryStoreError("no path configured for this store")
        payload = {
            "version": FORMAT_VERSION,
            "records": [record.to_dict() for record in self.list()],
        }
        _atomic_write_json(self._path, payload)
        logger.debug("saved %d memory records to %s", len(payload["records"]), self._path)

    def _live(self) -> list[MemoryRecord]:
        now = self._clock()
        return [record for record in self._records.values() if not record.is_expired(now)]

    def _after_mutation(self) -> None:
        if self._autosave and self._path is not None:
            self.save()

    def _load(self) -> None:
        assert self._path is not None
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise MemoryStoreError(f"cannot read memory file {self._path}: {exc}") from exc
        if not isinstance(raw, dict) or raw.get("version") != FORMAT_VERSION:
            raise MemoryStoreError(f"unsupported memory file format in {self._path}")
        entries = raw.get("records")
        if not isinstance(entries, list):
            raise MemoryStoreError("memory file 'records' must be a list")
        now = self._clock()
        for position, entry in enumerate(entries):
            record = _record_from_dict(entry, position)
            if not record.is_expired(now):
                self._records[record.id] = record
        logger.info("loaded %d memory records from %s", len(self._records), self._path)


def _is_positive_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _record_from_dict(entry: Any, position: int) -> MemoryRecord:
    where = f"records[{position}]"
    if not isinstance(entry, dict):
        raise MemoryStoreError(f"{where} must be an object")
    try:
        record_id = entry["id"]
        text = entry["text"]
        created_at = float(entry["created_at"])
        expires_raw = entry.get("expires_at")
        expires_at = float(expires_raw) if expires_raw is not None else None
        tags = tuple(entry.get("tags", []))
        metadata = entry.get("metadata", {})
    except (KeyError, TypeError, ValueError) as exc:
        raise MemoryStoreError(f"{where} is malformed: {exc}") from exc
    if not isinstance(record_id, str) or not record_id or not isinstance(text, str):
        raise MemoryStoreError(f"{where}: 'id' and 'text' must be non-empty strings")
    if not isinstance(metadata, dict):
        raise MemoryStoreError(f"{where}: 'metadata' must be an object")
    return MemoryRecord(
        id=record_id,
        text=text,
        created_at=created_at,
        expires_at=expires_at,
        tags=_normalize_tags(tags),
        metadata=metadata,
    )
