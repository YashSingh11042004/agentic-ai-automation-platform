"""Plan construction: validated step specs and a deterministic goal decomposer.

A *plan* is a goal plus an ordered list of steps. Each step has a title, an
optional tool name with JSON arguments, dependencies on other steps, and the
same resilience knobs the executor understands (``required``, ``timeout``,
``max_retries``).

:func:`build_plan` accepts plain dictionaries (what an LLM or an HTTP client
would send) and validates all of them, reporting every problem at once rather
than stopping at the first. :func:`decompose_goal` turns free text such as
``"fetch the report then summarize it and email the summary"`` into step specs
without any model call.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from planning.dag import DAG, DAGError, Task

logger = logging.getLogger(__name__)

MAX_GOAL_LENGTH = 4000
MAX_TITLE_LENGTH = 500
DEFAULT_MAX_STEPS = 50

_STEP_ID_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]{0,63}$")
_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_ALLOWED_FIELDS = frozenset(
    {"id", "title", "depends_on", "tool", "arguments", "required", "timeout", "max_retries"}
)

# Sentences end at terminal punctuation followed by whitespace, or at a line
# break / semicolon. Abbreviations such as "e.g." will split too; that is an
# accepted trade-off for a deterministic, dependency-free splitter.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|[\r\n;]+")
_CLAUSE_SPLIT_RE = re.compile(
    r"\s*,?\s*\b(?:and\s+then|then|after\s+that|after\s+which|afterwards|finally)\b\s*,?\s*",
    re.IGNORECASE,
)
_LEADING_CONNECTOR_RE = re.compile(r"^(?:and|also)\s+", re.IGNORECASE)
_TRAILING_PUNCTUATION = " .!?,;:"


class PlanValidationError(ValueError):
    """Raised by :func:`build_plan` when the input is invalid.

    ``problems`` holds one human-readable message per defect, each naming the
    field that is wrong, e.g. ``steps[2].depends_on: unknown step 'fetch'``.
    """

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        super().__init__("invalid plan: " + "; ".join(self.problems))


@dataclass(frozen=True, slots=True)
class PlanStep:
    """One validated step of a plan."""

    id: str
    title: str
    depends_on: tuple[str, ...] = ()
    tool: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    required: bool = True
    timeout: float | None = None
    max_retries: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "depends_on": list(self.depends_on),
            "tool": self.tool,
            "arguments": dict(self.arguments),
            "required": self.required,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
        }


@dataclass(frozen=True, slots=True)
class Plan:
    """A goal and its validated steps. Steps are kept in the order they were given."""

    goal: str
    steps: tuple[PlanStep, ...]

    def __len__(self) -> int:
        return len(self.steps)

    @property
    def ids(self) -> list[str]:
        return [step.id for step in self.steps]

    def step(self, step_id: str) -> PlanStep:
        """Return the step with ``step_id`` or raise ``KeyError``."""
        for candidate in self.steps:
            if candidate.id == step_id:
                return candidate
        raise KeyError(step_id)

    def to_dag(self) -> DAG:
        """Build a fresh :class:`DAG`; each task payload carries title, tool and arguments."""
        dag = DAG()
        for step in self.steps:
            dag.add_task(
                step.id,
                step.depends_on,
                payload={"title": step.title, "tool": step.tool, "arguments": dict(step.arguments)},
                required=step.required,
                timeout=step.timeout,
                max_retries=step.max_retries,
            )
        return dag

    def execution_order(self) -> list[str]:
        """Step ids in an order that respects dependencies."""
        return self.to_dag().topological_order()

    def to_dict(self) -> dict[str, Any]:
        return {"goal": self.goal, "steps": [step.to_dict() for step in self.steps]}


def _validate_goal(goal: Any, problems: list[str]) -> str:
    if not isinstance(goal, str):
        problems.append("goal: must be a string")
        return ""
    text = goal.strip()
    if not text:
        problems.append("goal: must not be empty")
    elif len(text) > MAX_GOAL_LENGTH:
        problems.append(f"goal: longer than {MAX_GOAL_LENGTH} characters")
    return text


def _check_timeout(where: str, value: Any, problems: list[str]) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        problems.append(f"{where}.timeout: must be a positive, finite number of seconds")
        return None
    return float(value)


def _check_max_retries(where: str, value: Any, problems: list[str]) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 20:
        problems.append(f"{where}.max_retries: must be an integer between 0 and 20")
        return None
    return value


def _parse_dependencies(
    where: str,
    raw: Any,
    previous_id: str | None,
    sequential: bool,
    problems: list[str],
) -> tuple[str, ...]:
    if raw is None:
        return (previous_id,) if sequential and previous_id is not None else ()
    if not isinstance(raw, (list, tuple)) or not all(isinstance(dep, str) for dep in raw):
        problems.append(f"{where}.depends_on: must be a list of step ids")
        return ()
    return tuple(dict.fromkeys(raw))


def _parse_step(
    index: int,
    spec: Any,
    previous_id: str | None,
    sequential: bool,
    problems: list[str],
) -> PlanStep | None:
    where = f"steps[{index}]"
    if not isinstance(spec, Mapping):
        problems.append(f"{where}: must be an object")
        return None
    before = len(problems)
    for key in spec:
        if key not in _ALLOWED_FIELDS:
            problems.append(f"{where}.{key}: unknown field")

    raw_id = spec.get("id", f"step-{index + 1}")
    step_id = ""
    if isinstance(raw_id, str) and _STEP_ID_RE.match(raw_id):
        step_id = raw_id
    else:
        problems.append(f"{where}.id: must match letters, digits, '_', '.', '-' (max 64 characters)")

    title = spec.get("title")
    if not isinstance(title, str) or not title.strip():
        problems.append(f"{where}.title: required non-empty string")
        title = ""
    elif len(title) > MAX_TITLE_LENGTH:
        problems.append(f"{where}.title: longer than {MAX_TITLE_LENGTH} characters")

    deps = _parse_dependencies(where, spec.get("depends_on"), previous_id, sequential, problems)

    tool = spec.get("tool")
    if tool is not None and (not isinstance(tool, str) or not _TOOL_NAME_RE.match(tool)):
        problems.append(f"{where}.tool: must be a 1-64 character name of letters, digits, '_' or '-'")
        tool = None

    arguments = spec.get("arguments")
    if arguments is None:
        arguments = {}
    elif not isinstance(arguments, Mapping):
        problems.append(f"{where}.arguments: must be an object")
        arguments = {}
    else:
        try:
            json.dumps(arguments, allow_nan=False)
        except (TypeError, ValueError):
            problems.append(f"{where}.arguments: must contain only JSON-serializable values")
            arguments = {}

    required = spec.get("required", True)
    if not isinstance(required, bool):
        problems.append(f"{where}.required: must be true or false")
        required = True

    timeout = _check_timeout(where, spec.get("timeout"), problems)
    max_retries = _check_max_retries(where, spec.get("max_retries"), problems)

    if len(problems) > before:
        return None
    return PlanStep(
        id=step_id,
        title=title.strip(),
        depends_on=deps,
        tool=tool,
        arguments=dict(arguments),
        required=required,
        timeout=timeout,
        max_retries=max_retries,
    )


def build_plan(
    goal: str,
    specs: Sequence[Mapping[str, Any]],
    *,
    sequential: bool = False,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> Plan:
    """Validate ``goal`` and step specs and return a :class:`Plan`.

    Each spec is a mapping with ``title`` (required) and optionally ``id``,
    ``depends_on``, ``tool``, ``arguments``, ``required``, ``timeout`` and
    ``max_retries``. Missing ids become ``step-<n>``. When ``sequential`` is
    true, a step without ``depends_on`` depends on the step before it.

    Raises:
        PlanValidationError: With every problem found. Duplicate ids, unknown
            dependencies and cycles are all reported here.
    """
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    problems: list[str] = []
    goal_text = _validate_goal(goal, problems)
    if not isinstance(specs, (list, tuple)):
        problems.append("steps: must be a list of step objects")
        raise PlanValidationError(problems)
    if not specs:
        problems.append("steps: at least one step is required")
    elif len(specs) > max_steps:
        problems.append(f"steps: {len(specs)} steps exceeds the limit of {max_steps}")

    steps: list[PlanStep] = []
    index_of: dict[str, int] = {}
    previous_id: str | None = None
    for index, spec in enumerate(specs[:max_steps]):
        step = _parse_step(index, spec, previous_id, sequential, problems)
        if step is None:
            continue
        if step.id in index_of:
            problems.append(f"steps[{index}].id: duplicate step id '{step.id}'")
            continue
        index_of[step.id] = index
        steps.append(step)
        previous_id = step.id

    for step in steps:
        for dep in step.depends_on:
            if dep not in index_of:
                problems.append(f"steps[{index_of[step.id]}].depends_on: unknown step '{dep}'")

    if problems:
        raise PlanValidationError(problems)
    plan = Plan(goal=goal_text, steps=tuple(steps))
    try:
        plan.to_dag().validate()
    except DAGError as exc:
        raise PlanValidationError([str(exc)]) from exc
    logger.debug("built plan with %d steps", len(plan))
    return plan


def _clean_fragment(fragment: str) -> str:
    text = _LEADING_CONNECTOR_RE.sub("", fragment.strip())
    text = text.rstrip(_TRAILING_PUNCTUATION).strip()
    if not any(ch.isalnum() for ch in text):
        return ""
    return text[0].upper() + text[1:]


def decompose_goal(goal: str, *, max_steps: int = 12) -> list[dict[str, Any]]:
    """Split free-text ``goal`` into ordered step specs.

    The text is split first into sentences (on ``.``, ``!``, ``?`` followed by
    whitespace, on line breaks and on semicolons), then each sentence is split
    on the connectors ``then``, ``and then``, ``after that``, ``after which``,
    ``afterwards`` and ``finally``. Every resulting fragment becomes a step that
    depends on the previous one, so the steps run in the stated order.

    Raises:
        TypeError: If ``goal`` is not a string.
        ValueError: If the goal is empty, has no actionable text, or would
            produce more than ``max_steps`` steps.
    """
    if not isinstance(goal, str):
        raise TypeError("goal must be a string")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    text = re.sub(r"[ \t\f\v]+", " ", goal).strip()
    if not text:
        raise ValueError("goal must not be empty")
    if len(text) > MAX_GOAL_LENGTH:
        raise ValueError(f"goal is longer than {MAX_GOAL_LENGTH} characters")

    fragments: list[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        for clause in _CLAUSE_SPLIT_RE.split(sentence):
            cleaned = _clean_fragment(clause)
            if cleaned:
                fragments.append(cleaned)
    if not fragments:
        raise ValueError("goal contains no actionable text")
    if len(fragments) > max_steps:
        raise ValueError(f"goal splits into {len(fragments)} steps, more than max_steps={max_steps}")

    specs: list[dict[str, Any]] = []
    for position, title in enumerate(fragments, start=1):
        spec: dict[str, Any] = {"id": f"step-{position}", "title": title}
        if position > 1:
            spec["depends_on"] = [f"step-{position - 1}"]
        specs.append(spec)
    return specs


def plan_from_goal(goal: str, *, max_steps: int = 12) -> Plan:
    """Decompose ``goal`` with :func:`decompose_goal` and validate the result."""
    return build_plan(goal, decompose_goal(goal, max_steps=max_steps), sequential=True)


def task_title(task: Task) -> str:
    """Human-readable title stored in a plan task's payload, or the task id."""
    title = task.payload.get("title")
    return title if isinstance(title, str) and title else task.id
