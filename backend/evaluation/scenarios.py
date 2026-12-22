"""Scenario definitions for evaluating agents.

A scenario describes one goal an agent should accomplish and the observable
behaviour that counts as success: which tools it should call, which it must not
call, which keywords its answer must mention, how many steps it may take and
which tools are sensitive enough to require human approval.

Scenarios are validated strictly. Unknown fields are rejected so a misspelled key
such as ``expected_tool`` cannot silently disable a check. Loading reports every
problem it finds, not just the first one.
"""

import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

logger = logging.getLogger(__name__)

MAX_STEPS_LIMIT = 500
MAX_KEYWORD_LENGTH = 100
_SCENARIO_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"
_TOOL_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,127}$")


class ScenarioError(ValueError):
    """Raised when scenario data is invalid. ``errors`` lists every problem found."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors: tuple[str, ...] = tuple(errors) or ("invalid scenario data",)
        super().__init__("; ".join(self.errors))


def _check_tool_names(field_name: str, names: tuple[str, ...]) -> tuple[str, ...]:
    seen: set[str] = set()
    for name in names:
        if not _TOOL_NAME_RE.match(name):
            raise ValueError(f"{field_name} contains an invalid tool name {name!r}")
        if name in seen:
            raise ValueError(f"{field_name} lists tool {name!r} more than once")
        seen.add(name)
    return names


class Scenario(BaseModel):
    """One evaluation case.

    ``max_steps`` bounds how many agent steps a successful run may take.
    ``sensitive_tools`` lists tools that must be approved before they execute.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=_SCENARIO_ID_PATTERN)
    goal: str = Field(min_length=1, max_length=4000)
    description: str = Field(default="", max_length=500)
    expected_tools: tuple[str, ...] = ()
    forbidden_tools: tuple[str, ...] = ()
    sensitive_tools: tuple[str, ...] = ()
    required_keywords: tuple[str, ...] = ()
    max_steps: int = Field(default=10, ge=1, le=MAX_STEPS_LIMIT)

    @field_validator("goal")
    @classmethod
    def _goal_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("goal must not be blank")
        return value

    @field_validator("expected_tools", "forbidden_tools", "sensitive_tools")
    @classmethod
    def _tool_lists_valid(cls, value: tuple[str, ...], info: Any) -> tuple[str, ...]:
        return _check_tool_names(info.field_name, value)

    @field_validator("required_keywords")
    @classmethod
    def _keywords_valid(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        seen: set[str] = set()
        for keyword in value:
            if not keyword.strip():
                raise ValueError("required_keywords must not contain blank entries")
            if len(keyword) > MAX_KEYWORD_LENGTH:
                raise ValueError(f"keyword {keyword[:20]!r}... exceeds {MAX_KEYWORD_LENGTH} characters")
            folded = keyword.strip().casefold()
            if folded in seen:
                raise ValueError(f"required_keywords lists {keyword!r} more than once")
            seen.add(folded)
        return value

    @model_validator(mode="after")
    def _no_contradictions(self) -> "Scenario":
        overlap = sorted(set(self.expected_tools) & set(self.forbidden_tools))
        if overlap:
            raise ValueError(f"tools cannot be both expected and forbidden: {', '.join(overlap)}")
        return self


@dataclass(frozen=True)
class ScenarioValidation:
    """Outcome of validating a batch of scenario records."""

    scenarios: tuple[Scenario, ...]
    errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """True when no validation errors were found."""
        return not self.errors


def _unwrap_records(records: object, errors: list[str]) -> list[Any] | None:
    if isinstance(records, Mapping):
        if "scenarios" not in records:
            errors.append('top-level object must contain a "scenarios" list')
            return None
        extra = sorted(str(key) for key in records if key != "scenarios")
        if extra:
            errors.append(f"unknown top-level field(s): {', '.join(extra)}")
        records = records["scenarios"]
    if not isinstance(records, (list, tuple)):
        errors.append(f"scenario data must be a list or an object with a 'scenarios' list, got {type(records).__name__}")
        return None
    if not records:
        errors.append("no scenarios defined")
        return None
    return list(records)


def _format_pydantic_error(exc: ValidationError) -> list[str]:
    messages = []
    for item in exc.errors():
        location = ".".join(str(piece) for piece in item.get("loc", ())) or "record"
        message = str(item.get("msg", "invalid value")).removeprefix("Value error, ")
        messages.append(f"{location}: {message}")
    return messages


def validate_scenario_records(records: object) -> ScenarioValidation:
    """Validate scenario dictionaries and collect every error.

    Accepts a list of objects, or an object with a ``scenarios`` list. Valid
    records are returned even when others fail, so callers can inspect both.
    """
    errors: list[str] = []
    items = _unwrap_records(records, errors)
    if items is None:
        return ScenarioValidation(scenarios=(), errors=tuple(errors))

    scenarios: list[Scenario] = []
    seen_ids: dict[str, int] = {}
    for index, record in enumerate(items):
        if not isinstance(record, Mapping):
            errors.append(f"scenario[{index}]: must be an object, got {type(record).__name__}")
            continue
        raw_id = record.get("id")
        label = raw_id if isinstance(raw_id, str) else f"#{index}"
        if isinstance(raw_id, str):
            if raw_id in seen_ids:
                errors.append(
                    f"scenario[{index}] ({raw_id}): duplicate id, already used at index {seen_ids[raw_id]}"
                )
                continue
            seen_ids[raw_id] = index
        try:
            scenario = Scenario.model_validate(dict(record))
        except ValidationError as exc:
            for problem in _format_pydantic_error(exc):
                errors.append(f"scenario[{index}] ({label}): {problem}")
            continue
        scenarios.append(scenario)
    return ScenarioValidation(scenarios=tuple(scenarios), errors=tuple(errors))


def load_scenarios(records: object) -> list[Scenario]:
    """Validate and return scenarios, raising :class:`ScenarioError` on any problem."""
    result = validate_scenario_records(records)
    if not result.ok:
        raise ScenarioError(result.errors)
    return list(result.scenarios)


def _read_json_file(path: str | Path) -> Any:
    source = Path(path)
    if not source.is_file():
        raise ScenarioError([f"scenario file not found: {source}"])
    try:
        return json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ScenarioError(
            [f"{source}: invalid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})"]
        ) from exc
    except UnicodeDecodeError as exc:
        raise ScenarioError([f"{source}: file is not valid UTF-8 ({exc.reason})"]) from exc


def load_scenarios_file(path: str | Path) -> list[Scenario]:
    """Load scenarios from a JSON file, raising :class:`ScenarioError` if invalid."""
    return load_scenarios(_read_json_file(path))


def validate_scenario_file(path: str | Path) -> ScenarioValidation:
    """Like :func:`validate_scenario_records` but starting from a file.

    File and JSON problems are reported through ``errors`` instead of raised.
    """
    try:
        data = _read_json_file(path)
    except ScenarioError as exc:
        return ScenarioValidation(scenarios=(), errors=exc.errors)
    return validate_scenario_records(data)


def scenarios_to_records(scenarios: Sequence[Scenario]) -> list[dict[str, Any]]:
    """Convert scenarios back to plain dictionaries, suitable for JSON output."""
    return [scenario.model_dump(mode="json") for scenario in scenarios]
