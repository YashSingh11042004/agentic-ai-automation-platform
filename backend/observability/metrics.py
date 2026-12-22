"""Thread-safe, in-process metrics with Prometheus text exposition.

A :class:`MetricsRegistry` owns named metrics. Each metric keeps one time series
per distinct combination of label values:

* :class:`Counter` only goes up.
* :class:`Gauge` can be set, incremented and decremented.
* :class:`Histogram` keeps cumulative bucket counts, a running sum and a bounded
  window of recent samples for exact percentile queries.

``MetricsRegistry.render_prometheus`` produces the text format understood by
Prometheus scrapers (version 0.0.4 of the exposition format).
"""

import bisect
import logging
import math
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger(__name__)

_METRIC_NAME_RE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
_LABEL_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")

DEFAULT_BUCKETS: tuple[float, ...] = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
)
DEFAULT_SAMPLE_WINDOW = 1024

LabelKey = tuple[str, ...]
Sample = tuple[str, tuple[tuple[str, str], ...], float]


class MetricError(ValueError):
    """Raised for invalid metric definitions, label sets or observed values."""


def percentile(values: Sequence[float], q: float) -> float:
    """Return the ``q``-th percentile (0-100) using linear interpolation.

    This matches the default method of NumPy (``linear``). A single value is
    returned unchanged for every ``q``.
    """
    if not values:
        raise MetricError("cannot compute a percentile of an empty sequence")
    if isinstance(q, bool) or not isinstance(q, (int, float)) or math.isnan(q) or not 0 <= q <= 100:
        raise MetricError(f"percentile must be between 0 and 100, got {q!r}")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (q / 100.0) * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def estimate_quantile(
    bounds: Sequence[float],
    cumulative_counts: Sequence[int],
    total: int,
    quantile: float,
) -> float | None:
    """Estimate a quantile (0-1) from cumulative bucket counts.

    Follows the approach of Prometheus ``histogram_quantile``: the value is
    linearly interpolated inside the bucket that contains the target rank. When
    the rank falls into the implicit ``+Inf`` bucket the highest finite bound is
    returned, because nothing better is known. Returns ``None`` when empty.
    """
    if total <= 0:
        return None
    if not 0 <= quantile <= 1:
        raise MetricError(f"quantile must be between 0 and 1, got {quantile!r}")
    rank = quantile * total
    lower_bound = 0.0 if bounds[0] > 0 else bounds[0]
    previous_count = 0
    for bound, cumulative in zip(bounds, cumulative_counts):
        if cumulative >= rank:
            in_bucket = cumulative - previous_count
            if in_bucket == 0:
                return float(bound)
            return lower_bound + (bound - lower_bound) * ((rank - previous_count) / in_bucket)
        lower_bound = bound
        previous_count = cumulative
    return float(bounds[-1])


def _finite(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MetricError(f"{what} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise MetricError(f"{what} must be finite, got {number}")
    return number


def _check_metric_name(name: str) -> None:
    if not isinstance(name, str) or not _METRIC_NAME_RE.match(name):
        raise MetricError(f"invalid metric name {name!r}")


def _escape_help(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\n", "\\n")


def _escape_label_value(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_value(value: float) -> str:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    if value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return repr(float(value))


def _format_labels(pairs: Sequence[tuple[str, str]]) -> str:
    if not pairs:
        return ""
    body = ",".join(f'{name}="{_escape_label_value(value)}"' for name, value in pairs)
    return "{" + body + "}"


class _Metric:
    """Common behaviour: validated name, label names and per-series storage."""

    kind = "untyped"

    def __init__(self, name: str, documentation: str, label_names: Sequence[str]) -> None:
        _check_metric_name(name)
        labels = tuple(label_names)
        seen: set[str] = set()
        for label in labels:
            if not isinstance(label, str) or not _LABEL_NAME_RE.match(label) or label.startswith("__"):
                raise MetricError(f"invalid label name {label!r} on metric {name!r}")
            if label in seen:
                raise MetricError(f"duplicate label {label!r} on metric {name!r}")
            seen.add(label)
        self.name = name
        self.documentation = documentation or name
        self.label_names: tuple[str, ...] = labels
        self._lock = threading.RLock()
        self._series: dict[LabelKey, Any] = {}

    def _key(self, labels: Mapping[str, Any] | None) -> LabelKey:
        supplied = dict(labels or {})
        expected = set(self.label_names)
        if set(supplied) != expected:
            missing = sorted(expected - set(supplied))
            unexpected = sorted(set(supplied) - expected)
            raise MetricError(
                f"metric {self.name!r} expects labels {list(self.label_names)}; "
                f"missing={missing}, unexpected={unexpected}"
            )
        return tuple(str(supplied[label]) for label in self.label_names)

    def series_count(self) -> int:
        """Number of distinct label combinations that have been observed."""
        with self._lock:
            return len(self._series)

    def signature(self) -> tuple[Any, ...]:
        """Identity used to detect conflicting re-registrations."""
        return (self.kind, self.label_names)

    def _empty_state(self) -> Any:
        raise NotImplementedError

    def _series_items(self) -> list[tuple[LabelKey, Any]]:
        """Return series sorted by label values; an unlabeled metric always has one."""
        items = sorted(self._series.items())
        if not items and not self.label_names:
            items = [((), self._empty_state())]
        return items

    def _pairs(self, key: LabelKey) -> tuple[tuple[str, str], ...]:
        return tuple(zip(self.label_names, key))

    def samples(self) -> list[Sample]:
        """Return ``(sample_name, label_pairs, value)`` tuples in exposition order."""
        raise NotImplementedError


class Counter(_Metric):
    """Monotonically increasing value, optionally split by labels."""

    kind = "counter"

    def inc(self, amount: float = 1.0, labels: Mapping[str, Any] | None = None) -> None:
        """Increase the series by ``amount``. Negative amounts are rejected."""
        value = _finite(amount, "amount")
        if value < 0:
            raise MetricError(f"counter {self.name!r} cannot decrease (amount={value})")
        key = self._key(labels)
        with self._lock:
            self._series[key] = self._series.get(key, 0.0) + value

    def value(self, labels: Mapping[str, Any] | None = None) -> float:
        """Current value of one series; unseen series read as zero."""
        key = self._key(labels)
        with self._lock:
            return float(self._series.get(key, 0.0))

    def _empty_state(self) -> float:
        return 0.0

    def samples(self) -> list[Sample]:
        with self._lock:
            return [(self.name, self._pairs(key), float(value)) for key, value in self._series_items()]


class Gauge(_Metric):
    """Value that can move up and down, optionally split by labels."""

    kind = "gauge"

    def set(self, value: float, labels: Mapping[str, Any] | None = None) -> None:
        """Replace the series value."""
        number = _finite(value, "value")
        key = self._key(labels)
        with self._lock:
            self._series[key] = number

    def inc(self, amount: float = 1.0, labels: Mapping[str, Any] | None = None) -> None:
        """Add ``amount`` (which may be negative) to the series."""
        delta = _finite(amount, "amount")
        key = self._key(labels)
        with self._lock:
            self._series[key] = self._series.get(key, 0.0) + delta

    def dec(self, amount: float = 1.0, labels: Mapping[str, Any] | None = None) -> None:
        """Subtract ``amount`` from the series."""
        self.inc(-_finite(amount, "amount"), labels)

    def value(self, labels: Mapping[str, Any] | None = None) -> float:
        """Current value of one series; unseen series read as zero."""
        key = self._key(labels)
        with self._lock:
            return float(self._series.get(key, 0.0))

    def _empty_state(self) -> float:
        return 0.0

    def samples(self) -> list[Sample]:
        with self._lock:
            return [(self.name, self._pairs(key), float(value)) for key, value in self._series_items()]


class _HistogramSeries:
    """Mutable state for one histogram label combination."""

    __slots__ = ("bucket_counts", "total", "count", "samples")

    def __init__(self, bucket_count: int, window: int) -> None:
        self.bucket_counts = [0] * bucket_count
        self.total = 0.0
        self.count = 0
        self.samples: deque[float] = deque(maxlen=window)


class Histogram(_Metric):
    """Distribution of observed values over fixed buckets.

    Bucket boundaries are upper-inclusive, and an implicit ``+Inf`` bucket is
    always present. Percentile queries use the most recent ``sample_window``
    observations, so they reflect recent behaviour rather than all of history.
    """

    kind = "histogram"

    def __init__(
        self,
        name: str,
        documentation: str,
        label_names: Sequence[str] = (),
        buckets: Sequence[float] | None = None,
        sample_window: int = DEFAULT_SAMPLE_WINDOW,
    ) -> None:
        if "le" in tuple(label_names):
            raise MetricError(f"label 'le' is reserved for histogram buckets ({name!r})")
        super().__init__(name, documentation, label_names)
        bounds = tuple(DEFAULT_BUCKETS if buckets is None else buckets)
        if not bounds:
            raise MetricError(f"histogram {name!r} needs at least one bucket")
        for bound in bounds:
            _finite(bound, f"bucket bound of {name!r}")
        if any(later <= earlier for earlier, later in zip(bounds, bounds[1:])):
            raise MetricError(f"histogram {name!r} buckets must be strictly increasing")
        if isinstance(sample_window, bool) or not isinstance(sample_window, int) or sample_window < 1:
            raise MetricError("sample_window must be a positive integer")
        self.buckets: tuple[float, ...] = tuple(float(b) for b in bounds)
        self.sample_window = sample_window

    def signature(self) -> tuple[Any, ...]:
        return (self.kind, self.label_names, self.buckets)

    def _empty_state(self) -> _HistogramSeries:
        return _HistogramSeries(len(self.buckets), self.sample_window)

    def observe(self, value: float, labels: Mapping[str, Any] | None = None) -> None:
        """Record one observation."""
        number = _finite(value, "value")
        key = self._key(labels)
        with self._lock:
            state = self._series.get(key)
            if state is None:
                state = self._series[key] = self._empty_state()
            index = bisect.bisect_left(self.buckets, number)
            if index < len(self.buckets):
                state.bucket_counts[index] += 1
            state.total += number
            state.count += 1
            state.samples.append(number)

    @contextmanager
    def time(self, labels: Mapping[str, Any] | None = None) -> Iterator[None]:
        """Context manager that observes the elapsed wall time in seconds."""
        started = time.perf_counter()
        try:
            yield
        finally:
            self.observe(time.perf_counter() - started, labels)

    def count(self, labels: Mapping[str, Any] | None = None) -> int:
        """Number of observations recorded for one series."""
        key = self._key(labels)
        with self._lock:
            state = self._series.get(key)
            return state.count if state else 0

    def sum(self, labels: Mapping[str, Any] | None = None) -> float:
        """Sum of all observations recorded for one series."""
        key = self._key(labels)
        with self._lock:
            state = self._series.get(key)
            return state.total if state else 0.0

    def percentile(self, q: float, labels: Mapping[str, Any] | None = None) -> float | None:
        """Exact percentile over the retained sample window, or ``None`` if empty."""
        key = self._key(labels)
        with self._lock:
            state = self._series.get(key)
            window = list(state.samples) if state else []
        if not window:
            return None
        return percentile(window, q)

    def estimated_quantile(self, quantile: float, labels: Mapping[str, Any] | None = None) -> float | None:
        """Quantile (0-1) estimated from bucket counts, like ``histogram_quantile``."""
        key = self._key(labels)
        with self._lock:
            state = self._series.get(key)
            if state is None:
                return None
            cumulative = []
            running = 0
            for bucket_count in state.bucket_counts:
                running += bucket_count
                cumulative.append(running)
            total = state.count
        return estimate_quantile(self.buckets, cumulative, total, quantile)

    def bucket_counts(self, labels: Mapping[str, Any] | None = None) -> dict[float, int]:
        """Cumulative count at each finite bucket bound."""
        key = self._key(labels)
        with self._lock:
            state = self._series.get(key)
            raw = list(state.bucket_counts) if state else [0] * len(self.buckets)
        result: dict[float, int] = {}
        running = 0
        for bound, bucket_count in zip(self.buckets, raw):
            running += bucket_count
            result[bound] = running
        return result

    def samples(self) -> list[Sample]:
        output: list[Sample] = []
        with self._lock:
            for key, state in self._series_items():
                base = self._pairs(key)
                running = 0
                for bound, bucket_count in zip(self.buckets, state.bucket_counts):
                    running += bucket_count
                    output.append((f"{self.name}_bucket", base + (("le", _format_value(bound)),), float(running)))
                output.append((f"{self.name}_bucket", base + (("le", "+Inf"),), float(state.count)))
                output.append((f"{self.name}_sum", base, float(state.total)))
                output.append((f"{self.name}_count", base, float(state.count)))
        return output


class MetricsRegistry:
    """Owns metric objects and renders them all at once.

    Asking for an existing name returns the same object as long as the kind,
    label names and histogram buckets match. Any mismatch raises
    :class:`MetricError` so two call sites cannot silently disagree.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._metrics: dict[str, _Metric] = {}

    def counter(self, name: str, documentation: str = "", labels: Sequence[str] = ()) -> Counter:
        """Return (creating if needed) a counter."""
        return self._register(lambda: Counter(name, documentation, labels))

    def gauge(self, name: str, documentation: str = "", labels: Sequence[str] = ()) -> Gauge:
        """Return (creating if needed) a gauge."""
        return self._register(lambda: Gauge(name, documentation, labels))

    def histogram(
        self,
        name: str,
        documentation: str = "",
        labels: Sequence[str] = (),
        buckets: Sequence[float] | None = None,
        sample_window: int = DEFAULT_SAMPLE_WINDOW,
    ) -> Histogram:
        """Return (creating if needed) a histogram."""
        return self._register(
            lambda: Histogram(name, documentation, labels, buckets, sample_window)
        )

    def _register(self, factory: Callable[[], _Metric]) -> Any:
        candidate = factory()
        with self._lock:
            existing = self._metrics.get(candidate.name)
            if existing is None:
                self._metrics[candidate.name] = candidate
                return candidate
            if existing.signature() != candidate.signature():
                raise MetricError(
                    f"metric {candidate.name!r} already registered as {existing.signature()}, "
                    f"cannot re-register as {candidate.signature()}"
                )
            return existing

    def get(self, name: str) -> _Metric:
        """Look up a registered metric by name."""
        with self._lock:
            if name not in self._metrics:
                raise KeyError(f"no metric named {name!r}")
            return self._metrics[name]

    def names(self) -> list[str]:
        """Sorted names of all registered metrics."""
        with self._lock:
            return sorted(self._metrics)

    def __contains__(self, name: object) -> bool:
        with self._lock:
            return name in self._metrics

    def __len__(self) -> int:
        with self._lock:
            return len(self._metrics)

    def render_prometheus(self) -> str:
        """Render every metric in Prometheus text exposition format."""
        with self._lock:
            metrics = [self._metrics[name] for name in sorted(self._metrics)]
        lines: list[str] = []
        for metric in metrics:
            lines.append(f"# HELP {metric.name} {_escape_help(metric.documentation)}")
            lines.append(f"# TYPE {metric.name} {metric.kind}")
            for sample_name, pairs, value in metric.samples():
                lines.append(f"{sample_name}{_format_labels(pairs)} {_format_value(value)}")
        return "\n".join(lines) + "\n" if lines else ""

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Plain-dict view of counters and gauges, useful for logs and tests."""
        with self._lock:
            metrics = list(self._metrics.values())
        view: dict[str, dict[str, Any]] = {}
        for metric in metrics:
            if isinstance(metric, Histogram):
                continue
            series = [
                {"labels": dict(pairs), "value": value}
                for _, pairs, value in metric.samples()
            ]
            view[metric.name] = {"type": metric.kind, "series": series}
        return view
