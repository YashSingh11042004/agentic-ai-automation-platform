"""Signed webhook delivery with retries and signature verification.

Each webhook body is a JSON envelope::

    {"event": ..., "delivery_id": ..., "timestamp": ..., "data": {...}}

The body is serialized once with sorted keys and compact separators, signed with
HMAC-SHA256 and sent in the ``X-Signature-256`` header as ``sha256=<hex>``. The
same bytes and signature are reused on every retry, so receivers can de-duplicate
on ``delivery_id``.

Retries happen on network errors, timeouts, HTTP 5xx and HTTP 429. Other 4xx and
3xx responses are treated as permanent and are not retried.
"""

import hashlib
import hmac
import json
import logging
import math
import re
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

SIGNATURE_HEADER = "X-Signature-256"
EVENT_HEADER = "X-Webhook-Event"
DELIVERY_HEADER = "X-Webhook-Delivery"
SIGNATURE_PREFIX = "sha256="
MAX_PAYLOAD_BYTES = 256 * 1024
MIN_SECRET_BYTES = 8
_EVENT_NAME_RE = re.compile(r"^[a-z][a-z0-9_.]{0,63}$")
_RETRYABLE_STATUS_CODES = frozenset({429})


class WebhookError(ValueError):
    """Raised for invalid configuration, unserializable payloads or bad signatures input."""


@dataclass(frozen=True)
class DeliveryResult:
    """Outcome of :meth:`WebhookSender.send`.

    ``errors`` records one entry per failed attempt, so a successful delivery
    after retries still shows what went wrong on the way.
    """

    delivery_id: str
    event: str
    ok: bool
    attempts: int
    status_code: int | None
    errors: tuple[str, ...]


def _secret_bytes(secret: str | bytes) -> bytes:
    if isinstance(secret, str):
        raw = secret.encode("utf-8")
    elif isinstance(secret, (bytes, bytearray)):
        raw = bytes(secret)
    else:
        raise WebhookError("secret must be str or bytes")
    if len(raw) < MIN_SECRET_BYTES:
        raise WebhookError(f"secret must be at least {MIN_SECRET_BYTES} bytes long")
    return raw


def build_payload(
    event: str,
    data: Mapping[str, Any],
    *,
    delivery_id: str | None = None,
    timestamp: str | None = None,
) -> bytes:
    """Serialize the webhook envelope to canonical JSON bytes.

    Raises :class:`WebhookError` for invalid event names, non-JSON values, NaN or
    infinite numbers, and bodies larger than :data:`MAX_PAYLOAD_BYTES`.
    """
    if not isinstance(event, str) or not _EVENT_NAME_RE.match(event):
        raise WebhookError(f"invalid event name {event!r}; use lowercase letters, digits, '_' and '.'")
    if not isinstance(data, Mapping):
        raise WebhookError("webhook data must be a mapping")
    envelope = {
        "event": event,
        "delivery_id": delivery_id or uuid.uuid4().hex,
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
        "data": dict(data),
    }
    try:
        body = json.dumps(envelope, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise WebhookError(f"webhook data is not JSON-serializable: {exc}") from exc
    encoded = body.encode("utf-8")
    if len(encoded) > MAX_PAYLOAD_BYTES:
        raise WebhookError(f"payload is {len(encoded)} bytes; the limit is {MAX_PAYLOAD_BYTES}")
    return encoded


def sign_body(secret: str | bytes, body: bytes) -> str:
    """Return the ``sha256=<hex>`` signature for a request body."""
    digest = hmac.new(_secret_bytes(secret), body, hashlib.sha256).hexdigest()
    return SIGNATURE_PREFIX + digest


def verify_signature(secret: str | bytes, body: bytes, signature: str | None) -> bool:
    """Check a received signature in constant time.

    Returns False for a missing header, a header without the ``sha256=`` prefix,
    or any mismatch. Never raises for attacker-controlled input.
    """
    if not isinstance(signature, str) or not signature.strip():
        return False
    expected = sign_body(secret, body).encode("ascii")
    received = signature.strip().encode("utf-8", errors="replace")
    return hmac.compare_digest(expected, received)


def _validate_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise WebhookError(f"webhook URL must be an absolute http(s) URL, got {url!r}")
    return url


class WebhookSender:
    """Posts signed webhook payloads and retries transient failures.

    Retry delays grow geometrically: ``backoff_base * backoff_factor ** (n - 1)``
    after the ``n``-th failed attempt, capped at ``max_backoff``. ``sleep`` is
    injectable so tests and callers can control waiting.

    Pass either ``client`` (an existing :class:`httpx.Client`) or ``transport``
    (for example an :class:`httpx.MockTransport` in tests). A client created here
    is closed by :meth:`close`.
    """

    def __init__(
        self,
        url: str,
        secret: str | bytes,
        *,
        max_attempts: int = 4,
        backoff_base: float = 0.5,
        backoff_factor: float = 2.0,
        max_backoff: float = 30.0,
        timeout_s: float = 5.0,
        headers: Mapping[str, str] | None = None,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._url = _validate_url(url)
        self._secret = _secret_bytes(secret)
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or not 1 <= max_attempts <= 10:
            raise WebhookError("max_attempts must be an integer between 1 and 10")
        for name, value in (("backoff_base", backoff_base), ("max_backoff", max_backoff)):
            if not math.isfinite(value) or value < 0:
                raise WebhookError(f"{name} must be a finite, non-negative number")
        if not math.isfinite(backoff_factor) or backoff_factor < 1:
            raise WebhookError("backoff_factor must be at least 1")
        if max_backoff < backoff_base:
            raise WebhookError("max_backoff must be at least backoff_base")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise WebhookError("timeout_s must be a positive number")
        self.max_attempts = max_attempts
        self.backoff_base = float(backoff_base)
        self.backoff_factor = float(backoff_factor)
        self.max_backoff = float(max_backoff)
        self._extra_headers = dict(headers or {})
        self._sleep = sleep
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(transport=transport, timeout=timeout_s)

    @property
    def url(self) -> str:
        """Destination URL."""
        return self._url

    def backoff_delay(self, failed_attempt: int) -> float:
        """Seconds to wait after the given failed attempt (1-based)."""
        if failed_attempt < 1:
            raise WebhookError("failed_attempt must be at least 1")
        delay = self.backoff_base * (self.backoff_factor ** (failed_attempt - 1))
        return min(self.max_backoff, delay)

    def send(self, event: str, data: Mapping[str, Any]) -> DeliveryResult:
        """Deliver one event, retrying transient failures.

        Serialization and configuration errors raise :class:`WebhookError`
        before any request is made. Delivery problems never raise; they are
        reported in the returned :class:`DeliveryResult`.
        """
        delivery_id = uuid.uuid4().hex
        body = build_payload(event, data, delivery_id=delivery_id)
        headers = {
            **self._extra_headers,
            "Content-Type": "application/json",
            SIGNATURE_HEADER: sign_body(self._secret, body),
            EVENT_HEADER: event,
            DELIVERY_HEADER: delivery_id,
        }
        errors: list[str] = []
        status_code: int | None = None
        attempts_made = 0
        for attempt in range(1, self.max_attempts + 1):
            attempts_made = attempt
            retryable = True
            try:
                response = self._client.post(self._url, content=body, headers=headers)
            except httpx.TransportError as exc:
                errors.append(f"attempt {attempt}: {type(exc).__name__}: {exc}")
                logger.warning("webhook %s attempt %d failed: %s", delivery_id, attempt, type(exc).__name__)
            else:
                status_code = response.status_code
                if 200 <= status_code < 300:
                    logger.info("webhook %s delivered on attempt %d", delivery_id, attempt)
                    return DeliveryResult(delivery_id, event, True, attempt, status_code, tuple(errors))
                errors.append(f"attempt {attempt}: HTTP {status_code}")
                retryable = status_code >= 500 or status_code in _RETRYABLE_STATUS_CODES
                if not retryable:
                    break
            if attempt < self.max_attempts and retryable:
                self._sleep(self.backoff_delay(attempt))
        logger.error("webhook %s not delivered after %d attempt(s)", delivery_id, attempts_made)
        return DeliveryResult(delivery_id, event, False, attempts_made, status_code, tuple(errors))

    def close(self) -> None:
        """Close the underlying HTTP client if this sender created it."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "WebhookSender":
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> None:
        self.close()
