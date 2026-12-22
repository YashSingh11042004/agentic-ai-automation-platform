"""Declarative approval rules for proposed tool calls.

A rule says which tools it covers (fnmatch globs), which argument predicates
must hold, the risk level of such a call and the decision to take. Rules are
plain data so they can live in a JSON or YAML file and be validated on load.

Example rule as a dict::

    {
        "id": "block-root-writes",
        "tools": ["file_*", "shell"],
        "predicates": [{"path": "path", "op": "regex", "value": "^/(etc|usr)/"}],
        "risk": "critical",
        "decision": "deny",
        "priority": 10,
        "reason": "system directories are off limits",
    }

:func:`load_rules` reports every validation problem at once, each prefixed with
the path of the offending field, e.g. ``rules[1].predicates[0].op``.
"""

from __future__ import annotations

import fnmatch
import logging
import math
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

logger = logging.getLogger(__name__)

_RULE_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
_MAX_REASON_LENGTH = 300
_MISSING: Any = object()


class RiskLevel(str, Enum):
    """Ordered risk classes. Comparisons use :attr:`rank`."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return _RISK_RANK[self]

    def at_least(self, other: RiskLevel) -> bool:
        return self.rank >= other.rank


_RISK_RANK: dict[RiskLevel, int] = {
    RiskLevel.LOW: 0,
    RiskLevel.MEDIUM: 1,
    RiskLevel.HIGH: 2,
    RiskLevel.CRITICAL: 3,
}


class Decision(str, Enum):
    """What the policy engine decides about a proposed action."""

    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    DENY = "deny"


OPERATORS: frozenset[str] = frozenset(
    {
        "equals",
        "not_equals",
        "contains",
        "not_contains",
        "in",
        "greater_than",
        "greater_or_equal",
        "less_than",
        "less_or_equal",
        "regex",
        "exists",
    }
)
_NUMERIC_OPERATORS = frozenset({"greater_than", "greater_or_equal", "less_than", "less_or_equal"})
_RULE_KEYS = frozenset({"id", "tools", "predicates", "risk", "decision", "priority", "reason", "enabled"})
_PREDICATE_KEYS = frozenset({"path", "op", "value"})


class RuleValidationError(ValueError):
    """Raised by :func:`load_rules`; ``errors`` lists one message per problem."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        super().__init__("invalid policy rules: " + "; ".join(self.errors))


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _json_equal(left: Any, right: Any) -> bool:
    """Equality that keeps booleans apart from numbers, unlike Python's ``==``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if _is_number(left) and _is_number(right):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return set(left) == set(right) and all(_json_equal(left[k], right[k]) for k in left)
    if left is None or right is None:
        return left is None and right is None
    return type(left) is type(right) and left == right


def lookup_path(arguments: Mapping[str, Any], path: str) -> Any:
    """Resolve a dotted path inside nested mappings; returns ``_MISSING`` if absent."""
    current: Any = arguments
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return _MISSING
        current = current[part]
    return current


@dataclass(frozen=True, slots=True)
class ArgPredicate:
    """A test on one argument, addressed by a dotted path such as ``options.recursive``.

    A missing path makes every operator false except ``exists`` with value
    ``false``. Numeric operators never match booleans or strings.
    """

    path: str
    op: str
    value: Any = None
    pattern: re.Pattern[str] | None = None

    def evaluate(self, arguments: Mapping[str, Any]) -> bool:
        actual = lookup_path(arguments, self.path)
        if self.op == "exists":
            return (actual is not _MISSING) == self.value
        if actual is _MISSING:
            return False
        try:
            return self._compare(actual)
        except TypeError:
            return False

    def _compare(self, actual: Any) -> bool:
        op = self.op
        if op == "equals":
            return _json_equal(actual, self.value)
        if op == "not_equals":
            return not _json_equal(actual, self.value)
        if op == "in":
            return any(_json_equal(actual, candidate) for candidate in self.value)
        if op in ("contains", "not_contains"):
            found = _contains(actual, self.value)
            if found is None:
                return False
            return found if op == "contains" else not found
        if op == "regex":
            return isinstance(actual, str) and self.pattern is not None and self.pattern.search(actual) is not None
        if op in _NUMERIC_OPERATORS:
            if not _is_number(actual):
                return False
            if op == "greater_than":
                return actual > self.value
            if op == "greater_or_equal":
                return actual >= self.value
            if op == "less_than":
                return actual < self.value
            return actual <= self.value
        raise ValueError(f"unknown operator {op!r}")


def _contains(container: Any, needle: Any) -> bool | None:
    """True/False when ``container`` supports containment, ``None`` otherwise."""
    if isinstance(container, str) and isinstance(needle, str):
        return needle in container
    if isinstance(container, list):
        return any(_json_equal(item, needle) for item in container)
    return None


@dataclass(frozen=True, slots=True)
class Rule:
    """An approval rule. Rules are evaluated by priority, lower numbers first."""

    id: str
    decision: Decision
    risk: RiskLevel = RiskLevel.LOW
    tools: tuple[str, ...] = ("*",)
    predicates: tuple[ArgPredicate, ...] = ()
    priority: int = 100
    reason: str = ""
    enabled: bool = True

    def applies_to(self, tool: str) -> bool:
        return any(fnmatch.fnmatchcase(tool, pattern) for pattern in self.tools)

    def matches(self, tool: str, arguments: Mapping[str, Any]) -> bool:
        """True when the rule is enabled, covers ``tool`` and all predicates hold."""
        if not self.enabled or not self.applies_to(tool):
            return False
        return all(predicate.evaluate(arguments) for predicate in self.predicates)


def _parse_predicate(spec: Any, where: str, errors: list[str]) -> ArgPredicate | None:
    if not isinstance(spec, Mapping):
        errors.append(f"{where}: must be an object")
        return None
    before = len(errors)
    for key in spec:
        if key not in _PREDICATE_KEYS:
            errors.append(f"{where}.{key}: unknown field")
    path = spec.get("path")
    if not isinstance(path, str) or not path or any(not part for part in path.split(".")):
        errors.append(f"{where}.path: must be a non-empty dotted field name")
    op = spec.get("op")
    if not isinstance(op, str) or op not in OPERATORS:
        errors.append(f"{where}.op: unknown operator {op!r}; expected one of {', '.join(sorted(OPERATORS))}")
        return None
    if "value" not in spec and op != "exists":
        errors.append(f"{where}.value: required for operator {op!r}")
        return None
    value = spec.get("value")
    pattern: re.Pattern[str] | None = None
    if op == "exists" and not isinstance(value, bool):
        errors.append(f"{where}.value: must be true or false for operator 'exists'")
    elif op == "in" and not isinstance(value, list):
        errors.append(f"{where}.value: must be a list for operator 'in'")
    elif op in _NUMERIC_OPERATORS and (not _is_number(value) or not math.isfinite(value)):
        errors.append(f"{where}.value: must be a finite number for operator {op!r}")
    elif op == "regex":
        if not isinstance(value, str):
            errors.append(f"{where}.value: must be a regular expression string")
        else:
            try:
                pattern = re.compile(value)
            except re.error as exc:
                errors.append(f"{where}.value: invalid regular expression: {exc}")
    if len(errors) > before:
        return None
    return ArgPredicate(path=path, op=op, value=value, pattern=pattern)


def _parse_rule(spec: Any, where: str, errors: list[str]) -> Rule | None:
    if not isinstance(spec, Mapping):
        errors.append(f"{where}: must be an object")
        return None
    before = len(errors)
    for key in spec:
        if key not in _RULE_KEYS:
            errors.append(f"{where}.{key}: unknown field")

    rule_id = spec.get("id")
    if not isinstance(rule_id, str) or not _RULE_ID_RE.match(rule_id):
        errors.append(f"{where}.id: required; 1-64 letters, digits, '_', '.' or '-'")

    raw_tools = spec.get("tools", "*")
    if isinstance(raw_tools, str):
        raw_tools = [raw_tools]
    tools: tuple[str, ...] = ()
    if not isinstance(raw_tools, list) or not raw_tools or not all(
        isinstance(item, str) and item.strip() for item in raw_tools
    ):
        errors.append(f"{where}.tools: must be a glob string or a non-empty list of glob strings")
    else:
        tools = tuple(item.strip() for item in raw_tools)

    raw_predicates = spec.get("predicates", [])
    predicates: list[ArgPredicate] = []
    if not isinstance(raw_predicates, list):
        errors.append(f"{where}.predicates: must be a list")
    else:
        for position, item in enumerate(raw_predicates):
            predicate = _parse_predicate(item, f"{where}.predicates[{position}]", errors)
            if predicate is not None:
                predicates.append(predicate)

    raw_risk = spec.get("risk", RiskLevel.LOW.value)
    risk = _parse_enum(RiskLevel, raw_risk, f"{where}.risk", errors)

    raw_decision = spec.get("decision")
    decision: Decision | None
    if raw_decision is not None:
        decision = _parse_enum(Decision, raw_decision, f"{where}.decision", errors)
    elif risk is None:
        decision = None
    else:
        decision = Decision.REQUIRE_APPROVAL if risk.at_least(RiskLevel.HIGH) else Decision.ALLOW

    priority = spec.get("priority", 100)
    if isinstance(priority, bool) or not isinstance(priority, int):
        errors.append(f"{where}.priority: must be an integer")
        priority = 100

    reason = spec.get("reason", "")
    if not isinstance(reason, str) or len(reason) > _MAX_REASON_LENGTH:
        errors.append(f"{where}.reason: must be a string of at most {_MAX_REASON_LENGTH} characters")
        reason = ""

    enabled = spec.get("enabled", True)
    if not isinstance(enabled, bool):
        errors.append(f"{where}.enabled: must be true or false")
        enabled = True

    if len(errors) > before or risk is None or decision is None:
        return None
    return Rule(
        id=rule_id,
        decision=decision,
        risk=risk,
        tools=tools,
        predicates=tuple(predicates),
        priority=priority,
        reason=reason,
        enabled=enabled,
    )


def _parse_enum(enum_type: type[Enum], raw: Any, where: str, errors: list[str]) -> Any:
    allowed = [member.value for member in enum_type]
    if isinstance(raw, str) and raw.strip().lower() in allowed:
        return enum_type(raw.strip().lower())
    errors.append(f"{where}: must be one of {', '.join(allowed)}; got {raw!r}")
    return None


def load_rules(specs: Sequence[Mapping[str, Any]]) -> list[Rule]:
    """Validate and convert rule dictionaries into :class:`Rule` objects.

    The decision defaults to ``require_approval`` for high or critical risk and
    to ``allow`` otherwise. Priorities default to 100; equal priorities keep
    file order.

    Raises:
        RuleValidationError: With one message per problem, each naming the
            field that is wrong. Duplicate ids are reported as well.
    """
    errors: list[str] = []
    if not isinstance(specs, (list, tuple)):
        raise RuleValidationError(["rules: must be a list of rule objects"])
    rules: list[Rule] = []
    first_seen: dict[str, int] = {}
    for index, spec in enumerate(specs):
        rule = _parse_rule(spec, f"rules[{index}]", errors)
        if rule is None:
            continue
        if rule.id in first_seen:
            errors.append(
                f"rules[{index}].id: duplicate rule id '{rule.id}' (first defined at rules[{first_seen[rule.id]}])"
            )
            continue
        first_seen[rule.id] = index
        rules.append(rule)
    if errors:
        raise RuleValidationError(errors)
    logger.debug("loaded %d policy rules", len(rules))
    return rules
