"""Async executor for DAG tasks.

Responsibilities:

* run ready tasks concurrently, bounded by a semaphore;
* retry failed attempts with exponential backoff and jitter;
* enforce a per-attempt timeout;
* cancel dependents of a task whose required dependency failed;
* stop dispatching new work when a :class:`~planning.budget.Budget` runs out.

The sleep function and the random source are injectable so tests can run the
retry logic instantly and deterministically.

Handlers may be plain functions or coroutine functions. A synchronous handler
runs on the event loop and cannot be interrupted by a timeout, so long blocking
work should be awaited through ``asyncio.to_thread`` inside an async handler.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Mapping

from planning.budget import Budget, BudgetExhaustedError
from planning.dag import DAG, Task

logger = logging.getLogger(__name__)

Handler = Callable[[Task, Mapping[str, Any]], Any]
Sleeper = Callable[[float], Awaitable[Any]]
RandomSource = Callable[[], float]


class TaskTimeoutError(Exception):
    """An attempt ran longer than its timeout and was cancelled."""

    def __init__(self, task_id: str, timeout: float) -> None:
        self.task_id = task_id
        self.timeout = timeout
        super().__init__(f"task '{task_id}' timed out after {timeout:g}s")


class TaskStatus(str, Enum):
    """Terminal state of a task after a run."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


_FAILURE_STATUSES = frozenset({TaskStatus.FAILED, TaskStatus.TIMED_OUT})


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """How failed attempts are retried.

    The delay before retry ``n`` (1-based) is
    ``min(max_delay, base_delay * multiplier ** (n - 1))``, then scaled by a
    random factor in ``[1 - jitter, 1 + jitter]``.

    Attributes:
        max_retries: Retries after the first attempt. ``0`` disables retries.
        base_delay: Delay before the first retry, in seconds.
        max_delay: Upper bound for any single delay.
        multiplier: Growth factor between consecutive delays.
        jitter: Fraction in ``[0, 1]`` by which each delay may vary.
        retry_on: Exception classes considered transient. Timeouts are
            retried only when a class covering :class:`TaskTimeoutError` is listed.
    """

    max_retries: int = 0
    base_delay: float = 0.5
    max_delay: float = 30.0
    multiplier: float = 2.0
    jitter: float = 0.2
    retry_on: tuple[type[BaseException], ...] = (Exception,)

    def __post_init__(self) -> None:
        if isinstance(self.max_retries, bool) or not isinstance(self.max_retries, int):
            raise ValueError("max_retries must be an integer")
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        for name in ("base_delay", "max_delay"):
            value = getattr(self, name)
            if not _is_number(value) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite, non-negative number")
        if self.max_delay < self.base_delay:
            raise ValueError("max_delay must be at least base_delay")
        if not _is_number(self.multiplier) or not math.isfinite(self.multiplier) or self.multiplier < 1:
            raise ValueError("multiplier must be a finite number >= 1")
        if not _is_number(self.jitter) or not 0.0 <= self.jitter <= 1.0:
            raise ValueError("jitter must be a number between 0 and 1")
        if not self.retry_on or not all(
            isinstance(kind, type) and issubclass(kind, BaseException) for kind in self.retry_on
        ):
            raise ValueError("retry_on must be a non-empty tuple of exception classes")

    def is_retryable(self, error: BaseException) -> bool:
        """True when ``error`` belongs to one of the transient exception classes."""
        return isinstance(error, self.retry_on)

    def delay_for(self, retry_number: int, rng: RandomSource = random.random) -> float:
        """Seconds to wait before retry ``retry_number`` (starting at 1).

        Raises ``ValueError`` when ``rng`` returns a value outside ``[0, 1]``.
        """
        if retry_number < 1:
            raise ValueError("retry_number starts at 1")
        if self.base_delay == 0:
            raw = 0.0
        else:
            try:
                growth = self.multiplier ** (retry_number - 1)
            except OverflowError:
                growth = math.inf
            raw = min(self.max_delay, self.base_delay * growth)
        if self.jitter > 0 and raw > 0:
            sample = float(rng())
            if not 0.0 <= sample <= 1.0:
                raise ValueError("rng must return values in the range [0, 1]")
            raw *= 1.0 + self.jitter * (2.0 * sample - 1.0)
        return min(self.max_delay, max(0.0, raw))


@dataclass(frozen=True, slots=True)
class TaskOutcome:
    """What happened to one task.

    ``error`` and ``error_type`` are strings so outcomes can be logged or
    serialized; the original exception is kept on ``exception``.
    """

    task_id: str
    status: TaskStatus
    result: Any = None
    error: str | None = None
    error_type: str | None = None
    attempts: int = 0
    duration: float = 0.0
    exception: BaseException | None = field(default=None, compare=False, repr=False)

    @property
    def succeeded(self) -> bool:
        return self.status is TaskStatus.SUCCEEDED


@dataclass(slots=True)
class ExecutionReport:
    """Outcomes of a run, keyed by task id in graph insertion order."""

    outcomes: dict[str, TaskOutcome]
    budget_exhausted: bool = False

    @property
    def ok(self) -> bool:
        """True when every task succeeded."""
        return all(outcome.succeeded for outcome in self.outcomes.values())

    def with_status(self, status: TaskStatus) -> list[str]:
        """Task ids that ended in ``status``, in graph order."""
        return [tid for tid, outcome in self.outcomes.items() if outcome.status is status]

    def results(self) -> dict[str, Any]:
        """Return values of the tasks that succeeded."""
        return {tid: outcome.result for tid, outcome in self.outcomes.items() if outcome.succeeded}

    def errors(self) -> dict[str, str]:
        """Error messages of tasks that failed, timed out or were cancelled."""
        return {
            tid: outcome.error
            for tid, outcome in self.outcomes.items()
            if not outcome.succeeded and outcome.error is not None
        }


async def _invoke(handler: Handler, task: Task, dep_results: Mapping[str, Any]) -> Any:
    value = handler(task, dep_results)
    if inspect.isawaitable(value):
        value = await value
    return value


async def _call_with_timeout(
    handler: Handler,
    task: Task,
    dep_results: Mapping[str, Any],
    timeout: float | None,
) -> Any:
    """Run one attempt; a timeout cancels the inner call and raises TaskTimeoutError.

    The inner call runs as its own future, so an exception raised *by* the
    handler is never mistaken for a timeout, even when it is a TimeoutError.
    """
    inner = asyncio.ensure_future(_invoke(handler, task, dep_results))
    try:
        done, _ = await asyncio.wait({inner}, timeout=timeout)
    except asyncio.CancelledError:
        inner.cancel()
        raise
    if inner in done:
        if inner.cancelled():
            raise RuntimeError(f"handler for task '{task.id}' was cancelled")
        return inner.result()
    inner.cancel()
    await asyncio.gather(inner, return_exceptions=True)
    raise TaskTimeoutError(task.id, float(timeout or 0.0))


class Executor:
    """Runs a :class:`DAG` with bounded concurrency and resilience settings.

    Args:
        max_concurrency: Maximum number of attempts running at the same time.
        default_timeout: Per-attempt timeout used when a task sets none.
        retry_policy: Retry settings; the default performs no retries.
        sleep: Coroutine function used for backoff delays.
        rng: Source of values in ``[0, 1)`` for jitter.
    """

    def __init__(
        self,
        *,
        max_concurrency: int = 4,
        default_timeout: float | None = None,
        retry_policy: RetryPolicy | None = None,
        sleep: Sleeper | None = None,
        rng: RandomSource | None = None,
    ) -> None:
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency < 1:
            raise ValueError("max_concurrency must be an integer >= 1")
        if default_timeout is not None and (
            not _is_number(default_timeout) or not math.isfinite(default_timeout) or default_timeout <= 0
        ):
            raise ValueError("default_timeout must be a positive number of seconds or None")
        if retry_policy is not None and not isinstance(retry_policy, RetryPolicy):
            raise TypeError("retry_policy must be a RetryPolicy instance")
        self.max_concurrency = max_concurrency
        self.default_timeout = float(default_timeout) if default_timeout is not None else None
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self.sleep: Sleeper = sleep if sleep is not None else asyncio.sleep
        self.rng: RandomSource = rng if rng is not None else random.random

    async def run(
        self,
        dag: DAG,
        handler: Handler,
        *,
        budget: Budget | None = None,
    ) -> ExecutionReport:
        """Execute every task in ``dag`` and return an :class:`ExecutionReport`.

        The graph is validated first, so a cycle or unknown dependency raises
        before anything runs. Errors inside tasks never propagate; they are
        recorded as outcomes. Cancelling the awaiting coroutine cancels every
        running attempt.
        """
        if not callable(handler):
            raise TypeError("handler must be callable")
        if budget is not None and not isinstance(budget, Budget):
            raise TypeError("budget must be a Budget instance or None")
        dag.validate()
        if len(dag) == 0:
            return ExecutionReport(outcomes={})
        logger.info("executing %d tasks (max_concurrency=%d)", len(dag), self.max_concurrency)
        report = await _ExecutionRun(self, dag, handler, budget).execute()
        counts = {status.value: len(report.with_status(status)) for status in TaskStatus}
        logger.info("run finished: %s", counts)
        return report


class _ExecutionRun:
    """State for a single call to :meth:`Executor.run`."""

    def __init__(
        self,
        executor: Executor,
        dag: DAG,
        handler: Handler,
        budget: Budget | None,
    ) -> None:
        self._executor = executor
        self._dag = dag
        self._handler = handler
        self._budget = budget
        self._outcomes: dict[str, TaskOutcome] = {}
        self._started: set[str] = set()
        self._running: dict[asyncio.Future[TaskOutcome], str] = {}
        self._semaphore = asyncio.Semaphore(executor.max_concurrency)
        self._budget_error: BudgetExhaustedError | None = None

    async def execute(self) -> ExecutionReport:
        total = len(self._dag)
        try:
            while len(self._outcomes) < total:
                self._cancel_blocked()
                if self._budget_error is None:
                    self._dispatch_ready()
                if self._budget_error is not None:
                    self._cancel_unstarted(f"not started: {self._budget_error}")
                if self._running:
                    await self._wait_for_some()
                elif len(self._outcomes) < total:
                    raise RuntimeError("executor made no progress; the task graph is inconsistent")
        finally:
            await self._stop_running()
        ordered = {task_id: self._outcomes[task_id] for task_id in self._dag.ids}
        return ExecutionReport(outcomes=ordered, budget_exhausted=self._budget_error is not None)

    def _blocking_reason(self, task: Task) -> str | None:
        for dep_id in task.dependencies:
            outcome = self._outcomes[dep_id]
            if outcome.status is TaskStatus.CANCELLED:
                return f"dependency '{dep_id}' was cancelled"
            if outcome.status in _FAILURE_STATUSES and self._dag.get(dep_id).required:
                return f"required dependency '{dep_id}' {outcome.status.value}"
        return None

    def _cancel_blocked(self) -> None:
        changed = True
        while changed:
            changed = False
            for task_id in self._dag.ready(self._outcomes):
                if task_id in self._started:
                    continue
                reason = self._blocking_reason(self._dag.get(task_id))
                if reason is None:
                    continue
                self._outcomes[task_id] = TaskOutcome(task_id, TaskStatus.CANCELLED, error=reason)
                logger.info("cancelled task %s: %s", task_id, reason)
                changed = True

    def _cancel_unstarted(self, reason: str) -> None:
        for task_id in self._dag.ids:
            if task_id not in self._started and task_id not in self._outcomes:
                self._outcomes[task_id] = TaskOutcome(task_id, TaskStatus.CANCELLED, error=reason)

    def _dispatch_ready(self) -> None:
        for task_id in self._dag.ready(self._outcomes):
            if task_id in self._started:
                continue
            if self._budget is not None:
                try:
                    self._budget.consume("steps")
                except BudgetExhaustedError as exc:
                    self._budget_error = exc
                    logger.warning("stopping dispatch: %s", exc)
                    return
            task = self._dag.get(task_id)
            dep_results = {
                dep: self._outcomes[dep].result
                for dep in task.dependencies
                if self._outcomes[dep].succeeded
            }
            self._started.add(task_id)
            future = asyncio.ensure_future(self._run_task(task, dep_results))
            self._running[future] = task_id

    async def _wait_for_some(self) -> None:
        done, _ = await asyncio.wait(set(self._running), return_when=asyncio.FIRST_COMPLETED)
        for future in done:
            task_id = self._running.pop(future)
            self._outcomes[task_id] = future.result()

    async def _stop_running(self) -> None:
        pending = [future for future in self._running if not future.done()]
        for future in pending:
            future.cancel()
        if pending:
            logger.warning("cancelling %d running task(s)", len(pending))
            await asyncio.gather(*pending, return_exceptions=True)
        self._running.clear()

    async def _run_task(self, task: Task, dep_results: Mapping[str, Any]) -> TaskOutcome:
        policy = self._executor.retry_policy
        timeout = task.timeout if task.timeout is not None else self._executor.default_timeout
        max_retries = task.max_retries if task.max_retries is not None else policy.max_retries
        started_at = time.monotonic()
        attempts = 0
        while True:
            attempts += 1
            try:
                async with self._semaphore:
                    value = await _call_with_timeout(self._handler, task, dep_results, timeout)
            except Exception as exc:  # noqa: BLE001 - every task failure becomes an outcome
                error: BaseException = exc
            else:
                return TaskOutcome(
                    task_id=task.id,
                    status=TaskStatus.SUCCEEDED,
                    result=value,
                    attempts=attempts,
                    duration=time.monotonic() - started_at,
                )

            retries_used = attempts - 1
            if retries_used < max_retries and policy.is_retryable(error):
                delay = policy.delay_for(attempts, self._executor.rng)
                logger.warning(
                    "task %s attempt %d failed (%s); retrying in %.3fs",
                    task.id, attempts, error, delay,
                )
                await self._executor.sleep(delay)
                continue

            status = TaskStatus.TIMED_OUT if isinstance(error, TaskTimeoutError) else TaskStatus.FAILED
            logger.error("task %s %s after %d attempt(s): %s", task.id, status.value, attempts, error)
            return TaskOutcome(
                task_id=task.id,
                status=status,
                error=str(error),
                error_type=type(error).__name__,
                attempts=attempts,
                duration=time.monotonic() - started_at,
                exception=error,
            )
