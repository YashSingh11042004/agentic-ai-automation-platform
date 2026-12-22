"""Cron expression parsing, next-run computation and a minute-granular job scheduler.

Supported syntax is the standard five-field format::

    minute(0-59)  hour(0-23)  day-of-month(1-31)  month(1-12 or jan-dec)  day-of-week(0-7 or sun-sat)

Each field accepts ``*``, single values, ``a-b`` ranges, ``a/n`` and ``a-b/n``
steps, ``*/n`` steps and comma-separated lists. Day-of-week ``7`` is Sunday, the
same as ``0``. Names are case-insensitive. Ranges that wrap around (``22-2``) are
rejected because they are ambiguous across fields.

Day matching follows the Vixie cron convention. If neither day-of-month nor
day-of-week starts with ``*``, a date matches when *either* field matches. If
either one does start with ``*`` (including forms such as ``*/2``), both fields must
match.

Expressions that can never match, such as ``0 0 31 2 *``, are rejected at parse
time.
"""

import logging
import re
import threading
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Mapping

logger = logging.getLogger(__name__)

SEARCH_YEARS = 400
MAX_RUNS_PER_QUERY = 1000
_RECENT_MINUTES_KEPT = 2048
_DIGITS_RE = re.compile(r"[0-9]+")
_MONTH_NAMES: Mapping[str, int] = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_DOW_NAMES: Mapping[str, int] = {"sun": 0, "mon": 1, "tue": 2, "wed": 3, "thu": 4, "fri": 5, "sat": 6}
_DAYS_IN_MONTH = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


class CronError(ValueError):
    """Raised for malformed or unsatisfiable cron expressions."""


class SchedulerError(ValueError):
    """Raised for invalid job definitions in :class:`JobScheduler`."""


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: Mapping[str, int] | None = None


_MINUTE = _FieldSpec("minute", 0, 59)
_HOUR = _FieldSpec("hour", 0, 23)
_DAY_OF_MONTH = _FieldSpec("day-of-month", 1, 31)
_MONTH = _FieldSpec("month", 1, 12, _MONTH_NAMES)
_DAY_OF_WEEK = _FieldSpec("day-of-week", 0, 7, _DOW_NAMES)


def _parse_value(token: str, spec: _FieldSpec) -> int:
    lowered = token.lower()
    if spec.names is not None and lowered in spec.names:
        return spec.names[lowered]
    if not _DIGITS_RE.fullmatch(token):
        expected = f"a number {spec.low}-{spec.high}"
        if spec.names is not None:
            expected += " or a name"
        raise CronError(f"{spec.name}: invalid value {token!r} (expected {expected})")
    value = int(token)
    if not spec.low <= value <= spec.high:
        raise CronError(f"{spec.name}: {value} is outside the allowed range {spec.low}-{spec.high}")
    return value


def _parse_field(text: str, spec: _FieldSpec) -> frozenset[int]:
    if not text:
        raise CronError(f"{spec.name}: field is empty")
    values: set[int] = set()
    for part in text.split(","):
        if not part:
            raise CronError(f"{spec.name}: empty item in list {text!r}")
        base, separator, step_text = part.partition("/")
        step = 1
        if separator:
            if "/" in step_text or not _DIGITS_RE.fullmatch(step_text) or int(step_text) == 0:
                raise CronError(f"{spec.name}: step must be a positive integer in {part!r}")
            step = int(step_text)
        if base == "*":
            start, end = spec.low, spec.high
        elif "-" in base:
            left, _, right = base.partition("-")
            start = _parse_value(left, spec)
            end = _parse_value(right, spec)
            if start > end:
                raise CronError(
                    f"{spec.name}: range {base!r} runs backwards (wrap-around ranges are not supported)"
                )
        else:
            start = _parse_value(base, spec)
            end = spec.high if separator else start
        values.update(range(start, end + 1, step))
    if spec.name == "day-of-week" and 7 in values:
        values.discard(7)
        values.add(0)
    return frozenset(values)


def _has_calendar_date(months: frozenset[int], days: frozenset[int]) -> bool:
    return any(day <= _DAYS_IN_MONTH[month - 1] for month in months for day in days)


@dataclass(frozen=True)
class CronExpression:
    """A parsed five-field cron expression.

    Create instances with :meth:`parse`. ``next_run`` works on the wall-clock
    fields of the datetime it is given and keeps its ``tzinfo``. It does not
    account for daylight-saving transitions.
    """

    source: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_star: bool
    dow_star: bool

    @classmethod
    def parse(cls, text: str) -> "CronExpression":
        """Parse and validate an expression, raising :class:`CronError` if it is invalid or can never match."""
        if not isinstance(text, str):
            raise CronError(f"cron expression must be a string, got {type(text).__name__}")
        fields = text.split()
        if len(fields) != 5:
            raise CronError(
                f"expected 5 fields (minute hour day-of-month month day-of-week), got {len(fields)}: {text!r}"
            )
        minute_text, hour_text, dom_text, month_text, dow_text = fields
        days = _parse_field(dom_text, _DAY_OF_MONTH)
        months = _parse_field(month_text, _MONTH)
        dom_star = dom_text.startswith("*")
        dow_star = dow_text.startswith("*")
        if (dom_star or dow_star) and not _has_calendar_date(months, days):
            raise CronError(f"expression can never match: no day {sorted(days)} exists in months {sorted(months)}")
        return cls(
            source=" ".join(fields),
            minutes=_parse_field(minute_text, _MINUTE),
            hours=_parse_field(hour_text, _HOUR),
            days_of_month=days,
            months=months,
            days_of_week=_parse_field(dow_text, _DAY_OF_WEEK),
            dom_star=dom_star,
            dow_star=dow_star,
        )

    def _day_matches(self, moment: datetime) -> bool:
        dom_ok = moment.day in self.days_of_month
        cron_weekday = (moment.weekday() + 1) % 7
        dow_ok = cron_weekday in self.days_of_week
        if self.dom_star or self.dow_star:
            return dom_ok and dow_ok
        return dom_ok or dow_ok

    def matches(self, moment: datetime) -> bool:
        """True when the minute of ``moment`` satisfies the expression (seconds are ignored)."""
        return (
            moment.month in self.months
            and moment.hour in self.hours
            and moment.minute in self.minutes
            and self._day_matches(moment)
        )

    def next_run(self, after: datetime) -> datetime:
        """First matching minute strictly after ``after``.

        Searches at most :data:`SEARCH_YEARS` years ahead. Every expression that
        passed :meth:`parse` matches within that window.
        """
        if not isinstance(after, datetime):
            raise TypeError("after must be a datetime")
        tzinfo = after.tzinfo
        current = after.replace(second=0, microsecond=0, tzinfo=None) + timedelta(minutes=1)
        last_year = current.year + SEARCH_YEARS
        while current.year <= last_year:
            if current.month not in self.months:
                year = current.year + (1 if current.month == 12 else 0)
                month = 1 if current.month == 12 else current.month + 1
                current = datetime(year, month, 1)
                continue
            if not self._day_matches(current):
                current = datetime(current.year, current.month, current.day) + timedelta(days=1)
                continue
            if current.hour not in self.hours:
                current = current.replace(minute=0) + timedelta(hours=1)
                continue
            if current.minute not in self.minutes:
                current += timedelta(minutes=1)
                continue
            return current.replace(tzinfo=tzinfo)
        raise CronError(f"no matching time for {self.source!r} within {SEARCH_YEARS} years")

    def next_runs(self, after: datetime, count: int) -> list[datetime]:
        """The next ``count`` matching minutes after ``after``, in order."""
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_RUNS_PER_QUERY:
            raise CronError(f"count must be an integer between 1 and {MAX_RUNS_PER_QUERY}")
        runs: list[datetime] = []
        cursor = after
        for _ in range(count):
            cursor = self.next_run(cursor)
            runs.append(cursor)
        return runs

    def iter_runs(self, after: datetime) -> Iterator[datetime]:
        """Endless iterator of matching minutes after ``after``."""
        cursor = after
        while True:
            cursor = self.next_run(cursor)
            yield cursor


@dataclass(frozen=True)
class DueJob:
    """A job that is due at the minute ``scheduled_for``."""

    name: str
    scheduled_for: datetime


@dataclass
class ScheduledJob:
    """A named job and the bookkeeping that prevents duplicate firing."""

    name: str
    expression: CronExpression
    recent_minutes: deque[datetime]


class JobScheduler:
    """Tracks named cron jobs and reports which ones are due.

    :meth:`tick` is meant to be called regularly, for example once per second. A
    job fires at most once per calendar minute, even when ``tick`` is called many
    times in that minute, or when the clock moves backwards and forwards again.
    The scheduler does not run anything itself; callers act on the returned
    :class:`DueJob` values.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, ScheduledJob] = {}

    def add(self, name: str, expression: str | CronExpression) -> None:
        """Register a job. Names must be unique and the expression must be valid."""
        if not isinstance(name, str) or not name.strip():
            raise SchedulerError("job name must be a non-empty string")
        parsed = expression if isinstance(expression, CronExpression) else CronExpression.parse(expression)
        with self._lock:
            if name in self._jobs:
                raise SchedulerError(f"job {name!r} already exists")
            self._jobs[name] = ScheduledJob(name, parsed, deque(maxlen=_RECENT_MINUTES_KEPT))

    def remove(self, name: str) -> bool:
        """Remove a job. Returns False when no such job exists."""
        with self._lock:
            return self._jobs.pop(name, None) is not None

    def names(self) -> list[str]:
        """Registered job names, sorted."""
        with self._lock:
            return sorted(self._jobs)

    def expression_of(self, name: str) -> CronExpression:
        """The parsed expression for one job."""
        with self._lock:
            if name not in self._jobs:
                raise SchedulerError(f"no job named {name!r}")
            return self._jobs[name].expression

    def next_run(self, name: str, after: datetime) -> datetime:
        """Next scheduled time for one job after ``after``."""
        return self.expression_of(name).next_run(after)

    def tick(self, now: datetime) -> list[DueJob]:
        """Return the jobs whose expression matches the minute of ``now``.

        Each job is returned at most once per minute. Repeated calls within the
        same minute return an empty list.
        """
        if not isinstance(now, datetime):
            raise TypeError("now must be a datetime")
        minute = now.replace(second=0, microsecond=0)
        due: list[DueJob] = []
        with self._lock:
            for name in sorted(self._jobs):
                job = self._jobs[name]
                if minute in job.recent_minutes or not job.expression.matches(minute):
                    continue
                job.recent_minutes.append(minute)
                due.append(DueJob(name=name, scheduled_for=minute))
        if due:
            logger.info("%d job(s) due at %s", len(due), minute.isoformat())
        return due
