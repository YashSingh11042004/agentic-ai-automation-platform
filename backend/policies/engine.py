"""Policy engine: evaluates proposed tool calls against rules and rate limits.

Evaluation order for one :class:`ProposedAction`:

1. The first enabled rule (by priority, then file order) whose tool globs and
   predicates match supplies the decision and risk. If none matches, the
   engine's defaults apply. The defaults are fail-closed: unknown tools
   require approval.
2. If that decision is not ``deny``, the per-tool rate limit is consulted. An
   exceeded limit turns the decision into ``deny``. Every call that reaches
   this step counts against the limit, including calls that will later be
   rejected by a human.
3. Each decision is appended to the optional audit log.

Rate limiting uses a sliding window. A call stamped ``t`` counts toward a
window ending at ``now`` while ``now - t < window_seconds``, so a call stops
counting exactly ``window_seconds`` after it was made.
"""

from __future__ import annotations

import fnmatch
import logging
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

from policies.audit import AuditLog
from policies.rules import Decision, RiskLevel, Rule

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ProposedAction:
    """A tool call the agent wants to make."""

    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)
    actor: str = "agent"

    def __post_init__(self) -> None:
        if not isinstance(self.tool, str) or not self.tool.strip():
            raise ValueError("tool must be a non-empty string")
        if not isinstance(self.arguments, Mapping):
            raise ValueError("arguments must be a mapping")
        if not isinstance(self.actor, str) or not self.actor:
            raise ValueError("actor must be a non-empty string")
        object.__setattr__(self, "arguments", dict(self.arguments))


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """Result of evaluating one action.

    ``matched_rule`` is ``None`` when defaults were applied. ``reasons`` are
    short sentences meant for a human reviewer.
    """

    tool: str
    decision: Decision
    risk: RiskLevel
    matched_rule: str | None
    reasons: tuple[str, ...]
    rate_limited: bool = False

    @property
    def allowed(self) -> bool:
        return self.decision is Decision.ALLOW

    @property
    def needs_approval(self) -> bool:
        return self.decision is Decision.REQUIRE_APPROVAL

    @property
    def denied(self) -> bool:
        return self.decision is Decision.DENY


@dataclass(frozen=True, slots=True)
class RateLimit:
    """At most ``max_calls`` calls in any window of ``window_seconds``."""

    max_calls: int
    window_seconds: float

    def __post_init__(self) -> None:
        if isinstance(self.max_calls, bool) or not isinstance(self.max_calls, int) or self.max_calls < 1:
            raise ValueError("max_calls must be a positive integer")
        if (
            isinstance(self.window_seconds, bool)
            or not isinstance(self.window_seconds, (int, float))
            or not math.isfinite(self.window_seconds)
            or self.window_seconds <= 0
        ):
            raise ValueError("window_seconds must be a positive, finite number")


class SlidingWindowRateLimiter:
    """Per-key sliding-window counter.

    Timestamps come from ``clock``, which should be monotonic. Keys are
    arbitrary strings; the engine uses tool names.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._calls: dict[str, deque[float]] = {}

    def _window(self, key: str, limit: RateLimit) -> deque[float]:
        now = self._clock()
        calls = self._calls.setdefault(key, deque())
        cutoff = now - limit.window_seconds
        while calls and calls[0] <= cutoff:
            calls.popleft()
        return calls

    def try_acquire(self, key: str, limit: RateLimit) -> bool:
        """Record a call and return True if it fits; a refused call is not recorded."""
        calls = self._window(key, limit)
        if len(calls) >= limit.max_calls:
            return False
        calls.append(self._clock())
        return True

    def remaining(self, key: str, limit: RateLimit) -> int:
        """Calls still allowed in the current window."""
        return max(0, limit.max_calls - len(self._window(key, limit)))

    def retry_after(self, key: str, limit: RateLimit) -> float:
        """Seconds until the next call would fit; 0.0 when one fits now."""
        calls = self._window(key, limit)
        if len(calls) < limit.max_calls:
            return 0.0
        return max(0.0, calls[0] + limit.window_seconds - self._clock())

    def reset(self, key: str | None = None) -> None:
        """Forget one key, or every key when ``key`` is None."""
        if key is None:
            self._calls.clear()
        else:
            self._calls.pop(key, None)


class PolicyEngine:
    """Evaluates :class:`ProposedAction` objects.

    Args:
        rules: Rules to consult. Disabled rules are ignored; duplicate ids are rejected.
        default_decision: Decision when no rule matches. Defaults to approval.
        default_risk: Risk reported when no rule matches.
        rate_limits: Mapping of tool glob to :class:`RateLimit`. The first glob
            in insertion order that matches a tool applies to it.
        limiter: Rate limiter to use; a new one is created when omitted.
        clock: Clock for the default limiter.
        audit: Optional log that receives one entry per evaluation.
    """

    def __init__(
        self,
        rules: Iterable[Rule] = (),
        *,
        default_decision: Decision = Decision.REQUIRE_APPROVAL,
        default_risk: RiskLevel = RiskLevel.MEDIUM,
        rate_limits: Mapping[str, RateLimit] | None = None,
        limiter: SlidingWindowRateLimiter | None = None,
        clock: Callable[[], float] = time.monotonic,
        audit: AuditLog | None = None,
    ) -> None:
        if not isinstance(default_decision, Decision):
            raise TypeError("default_decision must be a Decision")
        if not isinstance(default_risk, RiskLevel):
            raise TypeError("default_risk must be a RiskLevel")
        ordered = list(rules)
        seen: set[str] = set()
        for rule in ordered:
            if not isinstance(rule, Rule):
                raise TypeError("rules must contain Rule objects")
            if rule.id in seen:
                raise ValueError(f"duplicate rule id '{rule.id}'")
            seen.add(rule.id)
        indexed = sorted(enumerate(ordered), key=lambda pair: (pair[1].priority, pair[0]))
        self._rules: tuple[Rule, ...] = tuple(rule for _, rule in indexed)
        self._default_decision = default_decision
        self._default_risk = default_risk
        self._limits: dict[str, RateLimit] = {}
        for pattern, limit in (rate_limits or {}).items():
            if not isinstance(pattern, str) or not pattern:
                raise ValueError("rate limit keys must be non-empty tool globs")
            if not isinstance(limit, RateLimit):
                raise TypeError(f"rate limit for '{pattern}' must be a RateLimit")
            self._limits[pattern] = limit
        self._limiter = limiter if limiter is not None else SlidingWindowRateLimiter(clock)
        self._audit = audit

    @property
    def rules(self) -> tuple[Rule, ...]:
        """Rules in evaluation order."""
        return self._rules

    @property
    def limiter(self) -> SlidingWindowRateLimiter:
        return self._limiter

    def find_rule(self, tool: str, arguments: Mapping[str, Any] | None = None) -> Rule | None:
        """First rule that matches, without touching rate limits or the audit log."""
        payload = dict(arguments or {})
        for rule in self._rules:
            if rule.matches(tool, payload):
                return rule
        return None

    def evaluate(self, action: ProposedAction) -> PolicyDecision:
        """Decide what should happen to ``action``. See the module docstring for the order."""
        if not isinstance(action, ProposedAction):
            raise TypeError("evaluate() expects a ProposedAction")
        matched = self.find_rule(action.tool, action.arguments)
        if matched is not None:
            decision = matched.decision
            risk = matched.risk
            reasons = [f"matched rule '{matched.id}' (priority {matched.priority})"]
            if matched.reason:
                reasons.append(matched.reason)
        else:
            decision = self._default_decision
            risk = self._default_risk
            reasons = ["no rule matched; default decision applied"]
        reasons.append(f"risk level is {risk.value}")

        rate_limited = False
        if decision is not Decision.DENY:
            rate_limited, decision, reasons = self._apply_rate_limit(action.tool, decision, reasons)

        if decision is Decision.REQUIRE_APPROVAL:
            reasons.append("requires human approval before execution")
        elif decision is Decision.DENY and not rate_limited:
            reasons.append("action is denied by policy")

        result = PolicyDecision(
            tool=action.tool,
            decision=decision,
            risk=risk,
            matched_rule=matched.id if matched is not None else None,
            reasons=tuple(reasons),
            rate_limited=rate_limited,
        )
        self._record(action, result)
        return result

    def _limit_for(self, tool: str) -> tuple[str, RateLimit] | None:
        for pattern, limit in self._limits.items():
            if fnmatch.fnmatchcase(tool, pattern):
                return pattern, limit
        return None

    def _apply_rate_limit(
        self,
        tool: str,
        decision: Decision,
        reasons: list[str],
    ) -> tuple[bool, Decision, list[str]]:
        found = self._limit_for(tool)
        if found is None:
            return False, decision, reasons
        pattern, limit = found
        if self._limiter.try_acquire(tool, limit):
            return False, decision, reasons
        wait = self._limiter.retry_after(tool, limit)
        reasons = reasons + [
            f"rate limit of {limit.max_calls} calls per {limit.window_seconds:g}s exceeded "
            f"for '{tool}' (pattern '{pattern}'); retry after {wait:.3f}s"
        ]
        logger.warning("rate limit exceeded for tool %s", tool)
        return True, Decision.DENY, reasons

    def _record(self, action: ProposedAction, result: PolicyDecision) -> None:
        if self._audit is None:
            return
        self._audit.append({
            "event": "policy_decision",
            "tool": action.tool,
            "actor": action.actor,
            "decision": result.decision.value,
            "risk": result.risk.value,
            "matched_rule": result.matched_rule,
            "rate_limited": result.rate_limited,
        })
