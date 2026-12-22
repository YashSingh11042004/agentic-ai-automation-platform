"""Step, tool-call and wall-clock budget tracking for plan execution.

A :class:`Budget` is a small, synchronous accounting object. Callers charge it
before doing work (``consume``) and it raises :class:`BudgetExhaustedError`
instead of letting the work start when a limit would be exceeded. A failed
charge leaves the counters untouched, so the budget stays consistent after the
error is handled.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Callable

logger = logging.getLogger(__name__)

RESOURCE_STEPS = "steps"
RESOURCE_TOOL_CALLS = "tool_calls"
RESOURCE_TIME = "time"
COUNTED_RESOURCES = (RESOURCE_STEPS, RESOURCE_TOOL_CALLS)


class BudgetExhaustedError(RuntimeError):
    """Raised when charging a resource would exceed its limit.

    Attributes:
        resource: ``"steps"``, ``"tool_calls"`` or ``"time"``.
        limit: The configured limit (seconds for ``"time"``).
        used: How much had been consumed when the charge was refused.
    """

    def __init__(self, resource: str, limit: float, used: float) -> None:
        self.resource = resource
        self.limit = limit
        self.used = used
        unit = " seconds" if resource == RESOURCE_TIME else ""
        super().__init__(
            f"{resource} budget exhausted: limit is {limit:g}{unit}, already used {used:g}{unit}"
        )


def _check_limit(name: str, value: object, *, integer: bool) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number or None")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite, non-negative number or None")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} must be an integer or None")


@dataclass(frozen=True, slots=True)
class BudgetLimits:
    """Limits for one run. ``None`` means unlimited.

    Attributes:
        max_steps: Number of plan steps (task dispatches) allowed.
        max_tool_calls: Number of tool invocations allowed.
        max_seconds: Wall-clock seconds from budget creation.
    """

    max_steps: int | None = None
    max_tool_calls: int | None = None
    max_seconds: float | None = None

    def __post_init__(self) -> None:
        _check_limit("max_steps", self.max_steps, integer=True)
        _check_limit("max_tool_calls", self.max_tool_calls, integer=True)
        _check_limit("max_seconds", self.max_seconds, integer=False)


class Budget:
    """Tracks consumption of steps and tool calls against :class:`BudgetLimits`.

    The clock is injectable so tests can move time without sleeping.
    """

    def __init__(
        self,
        limits: BudgetLimits | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._limits = limits if limits is not None else BudgetLimits()
        self._clock = clock
        self._started_at = clock()
        self._used: dict[str, int] = {RESOURCE_STEPS: 0, RESOURCE_TOOL_CALLS: 0}

    @property
    def limits(self) -> BudgetLimits:
        return self._limits

    def elapsed(self) -> float:
        """Seconds since the budget was created."""
        return max(0.0, self._clock() - self._started_at)

    def used(self, resource: str) -> int:
        """Units already consumed of a counted resource."""
        return self._used[self._validate_resource(resource)]

    def remaining(self, resource: str) -> int | None:
        """Units left for a counted resource, or ``None`` when unlimited."""
        name = self._validate_resource(resource)
        limit = self._limit_for(name)
        if limit is None:
            return None
        return max(0, limit - self._used[name])

    def remaining_seconds(self) -> float | None:
        """Seconds left before the time limit, or ``None`` when unlimited."""
        if self._limits.max_seconds is None:
            return None
        return max(0.0, self._limits.max_seconds - self.elapsed())

    def check_time(self) -> None:
        """Raise :class:`BudgetExhaustedError` once the time limit has passed."""
        limit = self._limits.max_seconds
        if limit is None:
            return
        elapsed = self.elapsed()
        if elapsed > limit:
            raise BudgetExhaustedError(RESOURCE_TIME, limit, round(elapsed, 3))

    def consume(self, resource: str, amount: int = 1) -> int | None:
        """Charge ``amount`` units of a counted resource and return what remains.

        The wall-clock limit is checked first, so a run past its deadline cannot
        keep dispatching work. Raises :class:`BudgetExhaustedError` without
        changing any counter when the charge does not fit. Returns ``None`` when
        the resource is unlimited.
        """
        name = self._validate_resource(resource)
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 1:
            raise ValueError("amount must be a positive integer")
        self.check_time()
        limit = self._limit_for(name)
        used = self._used[name]
        if limit is not None and used + amount > limit:
            logger.warning("%s budget exhausted (limit %d, used %d)", name, limit, used)
            raise BudgetExhaustedError(name, limit, used)
        self._used[name] = used + amount
        return self.remaining(name)

    def exhausted(self) -> bool:
        """True when any limit has been reached or passed."""
        for name in COUNTED_RESOURCES:
            remaining = self.remaining(name)
            if remaining is not None and remaining == 0:
                return True
        remaining_time = self.remaining_seconds()
        return remaining_time is not None and remaining_time <= 0.0

    def snapshot(self) -> dict[str, float | int | None]:
        """Plain-dict view for logs and API responses."""
        return {
            "steps_used": self._used[RESOURCE_STEPS],
            "steps_remaining": self.remaining(RESOURCE_STEPS),
            "tool_calls_used": self._used[RESOURCE_TOOL_CALLS],
            "tool_calls_remaining": self.remaining(RESOURCE_TOOL_CALLS),
            "elapsed_seconds": round(self.elapsed(), 6),
            "seconds_remaining": self.remaining_seconds(),
        }

    def _limit_for(self, name: str) -> int | None:
        if name == RESOURCE_STEPS:
            return self._limits.max_steps
        return self._limits.max_tool_calls

    @staticmethod
    def _validate_resource(resource: str) -> str:
        if resource not in COUNTED_RESOURCES:
            raise ValueError(
                f"unknown resource {resource!r}; expected one of {', '.join(COUNTED_RESOURCES)}"
            )
        return resource
