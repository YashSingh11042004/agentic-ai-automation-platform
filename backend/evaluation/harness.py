"""Run evaluation scenarios against an agent and aggregate the outcomes.

The agent is any callable that takes a :class:`Scenario` and returns a run result
(see :func:`evaluation.scorers.coerce_run_result` for the accepted shapes). Each
scenario runs on its own worker thread so that:

* an exception inside the agent is recorded as an ``error`` for that scenario only;
* a scenario that exceeds ``timeout_s`` is recorded as ``timeout`` and the
  harness moves on.

Python cannot forcibly stop a thread. A timed-out agent keeps running in the
background until it returns, so agents should honour their own internal limits
where possible.
"""

import concurrent.futures
import logging
import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Literal

from evaluation.scenarios import Scenario
from evaluation.scorers import (
    DEFAULT_THRESHOLD,
    RunResult,
    RunResultError,
    ScenarioScore,
    _check_threshold,
    coerce_run_result,
    score_scenario,
)

logger = logging.getLogger(__name__)

ScenarioStatus = Literal["passed", "failed", "error", "timeout"]
AgentCallable = Callable[[Scenario], Any]
DEFAULT_TIMEOUT_S = 30.0


@dataclass(frozen=True)
class ScenarioResult:
    """Outcome of running one scenario.

    ``score`` and ``run`` are ``None`` for errors and timeouts, since no complete
    run was observed.
    """

    scenario_id: str
    status: ScenarioStatus
    duration_s: float
    run: RunResult | None = None
    score: ScenarioScore | None = None
    error: str | None = None

    @property
    def overall(self) -> float:
        """Overall score; errors and timeouts count as 0.0."""
        return self.score.overall if self.score is not None else 0.0


@dataclass(frozen=True)
class EvalSummary:
    """Aggregate of a full evaluation pass."""

    results: tuple[ScenarioResult, ...]
    duration_s: float
    threshold: float = DEFAULT_THRESHOLD

    def count(self, status: ScenarioStatus) -> int:
        """Number of scenarios that ended with ``status``."""
        return sum(1 for result in self.results if result.status == status)

    @property
    def total(self) -> int:
        """Number of scenarios evaluated."""
        return len(self.results)

    @property
    def passed(self) -> int:
        """Scenarios that met every scorer."""
        return self.count("passed")

    @property
    def failed(self) -> int:
        """Scenarios that ran but missed at least one scorer."""
        return self.count("failed")

    @property
    def errors(self) -> int:
        """Scenarios where the agent raised or returned an invalid result."""
        return self.count("error")

    @property
    def timeouts(self) -> int:
        """Scenarios that exceeded the time limit."""
        return self.count("timeout")

    @property
    def pass_rate(self) -> float:
        """Passed scenarios divided by total; 0.0 for an empty pass."""
        return self.passed / self.total if self.total else 0.0

    @property
    def mean_score(self) -> float:
        """Mean overall score across all scenarios; errors and timeouts count as zero."""
        if not self.results:
            return 0.0
        return sum(result.overall for result in self.results) / len(self.results)

    def scorer_means(self) -> dict[str, float]:
        """Mean value of each scorer over the scenarios that were scored."""
        totals: dict[str, float] = {}
        counts: dict[str, int] = {}
        for result in self.results:
            if result.score is None:
                continue
            for item in result.score.scores:
                totals[item.name] = totals.get(item.name, 0.0) + item.score
                counts[item.name] = counts.get(item.name, 0) + 1
        return {name: totals[name] / counts[name] for name in sorted(totals)}


class EvalHarness:
    """Runs scenarios one by one against an agent callable."""

    def __init__(
        self,
        agent: AgentCallable,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        threshold: float = DEFAULT_THRESHOLD,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if not callable(agent):
            raise TypeError("agent must be callable")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError(f"timeout_s must be a positive finite number, got {timeout_s!r}")
        self._agent = agent
        self._timeout_s = float(timeout_s)
        self._threshold = _check_threshold(threshold)
        self._clock = clock

    @property
    def timeout_s(self) -> float:
        """Per-scenario time limit in seconds."""
        return self._timeout_s

    def run_scenario(self, scenario: Scenario) -> ScenarioResult:
        """Run a single scenario and classify the outcome."""
        started = self._clock()
        executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"eval-{scenario.id}"
        )
        future = executor.submit(self._agent, scenario)
        try:
            raw = future.result(timeout=self._timeout_s)
        except concurrent.futures.TimeoutError:
            future.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
            logger.warning("scenario %s timed out after %.3fs", scenario.id, self._timeout_s)
            return ScenarioResult(
                scenario_id=scenario.id,
                status="timeout",
                duration_s=self._clock() - started,
                error=f"agent did not finish within {self._timeout_s:g}s",
            )
        except Exception as exc:
            executor.shutdown(wait=False)
            logger.warning("scenario %s raised %s", scenario.id, type(exc).__name__)
            return ScenarioResult(
                scenario_id=scenario.id,
                status="error",
                duration_s=self._clock() - started,
                error=f"{type(exc).__name__}: {exc}",
            )
        executor.shutdown(wait=False)

        try:
            run = coerce_run_result(raw)
        except RunResultError as exc:
            return ScenarioResult(
                scenario_id=scenario.id,
                status="error",
                duration_s=self._clock() - started,
                error=f"invalid run result: {exc}",
            )
        score = score_scenario(scenario, run, threshold=self._threshold)
        status: ScenarioStatus = "passed" if score.passed else "failed"
        return ScenarioResult(
            scenario_id=scenario.id,
            status=status,
            duration_s=self._clock() - started,
            run=run,
            score=score,
            error=run.error,
        )

    def run(self, scenarios: Iterable[Scenario]) -> EvalSummary:
        """Run every scenario in order and aggregate the results.

        Scenario ids must be unique, because reports and baselines key on them.
        """
        items = list(scenarios)
        seen: set[str] = set()
        for scenario in items:
            if not isinstance(scenario, Scenario):
                raise TypeError(f"expected Scenario instances, got {type(scenario).__name__}")
            if scenario.id in seen:
                raise ValueError(f"duplicate scenario id {scenario.id!r}")
            seen.add(scenario.id)
        started = self._clock()
        results = []
        for scenario in items:
            result = self.run_scenario(scenario)
            logger.info("scenario %s -> %s (%.3fs)", scenario.id, result.status, result.duration_s)
            results.append(result)
        return EvalSummary(
            results=tuple(results),
            duration_s=self._clock() - started,
            threshold=self._threshold,
        )
