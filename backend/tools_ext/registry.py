"""Tool registry: named tools with JSON input schemas, risk levels and validated calls.

Each tool has a name, a description, an object-typed JSON input schema, a risk
level from :mod:`policies.rules` and a handler that receives the validated
argument dictionary. Before a handler runs, arguments get schema defaults
applied and are checked against the schema, so handlers can rely on their
input shape.

:meth:`ToolRegistry.definitions` exports tools in the format the Anthropic
Messages API expects (a list of ``name``, ``description`` and ``input_schema``
dictionaries), so the registry can be passed straight to a ``tools=`` argument.
"""

from __future__ import annotations

import copy
import logging
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from policies.rules import RiskLevel
from tools_ext.json_schema import SchemaDefinitionError, SchemaValidator
from tools_ext.safe_eval import safe_eval
from tools_ext.text_tools import (
    flesch_reading_ease,
    redact_emails,
    slugify,
    unified_diff,
    word_count,
)

logger = logging.getLogger(__name__)

TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
MAX_DESCRIPTION_LENGTH = 1024

Handler = Callable[[dict[str, Any]], Any]


class ToolRegistryError(Exception):
    """Base class for registry errors (bad registration, unknown tool, schema problems)."""


class UnknownToolError(ToolRegistryError):
    """No tool with the requested name is registered."""

    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(f"unknown tool '{name}'")


class ToolInputError(ToolRegistryError):
    """Arguments do not satisfy the tool's input schema. ``errors`` lists each problem."""

    def __init__(self, name: str, errors: list[str]) -> None:
        self.name = name
        self.errors = list(errors)
        super().__init__(f"invalid input for tool '{name}': " + "; ".join(self.errors))


class ToolExecutionError(ToolRegistryError):
    """The handler raised. The original exception is available as ``__cause__``."""

    def __init__(self, name: str, cause: BaseException) -> None:
        self.name = name
        super().__init__(f"tool '{name}' failed: {type(cause).__name__}: {cause}")


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Registered tool metadata. The handler is not part of the exported definition."""

    name: str
    description: str
    input_schema: dict[str, Any]
    risk: RiskLevel
    handler: Handler

    def definition(self) -> dict[str, Any]:
        """Anthropic tool definition: ``name``, ``description`` and ``input_schema``."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": copy.deepcopy(self.input_schema),
        }


def _apply_defaults(schema: Mapping[str, Any], arguments: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(arguments)
    for name, subschema in schema.get("properties", {}).items():
        if name not in result and isinstance(subschema, Mapping) and "default" in subschema:
            result[name] = copy.deepcopy(subschema["default"])
    return result


class ToolRegistry:
    """Holds tools and validates every call against its schema."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._validators: dict[str, SchemaValidator] = {}

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    @property
    def names(self) -> list[str]:
        """Tool names in registration order."""
        return list(self._tools)

    def register(
        self,
        name: str,
        description: str,
        input_schema: Mapping[str, Any],
        handler: Handler,
        *,
        risk: RiskLevel = RiskLevel.LOW,
        replace: bool = False,
    ) -> ToolSpec:
        """Add a tool.

        Raises:
            ToolRegistryError: For a bad name or description, a schema that is not
                an object schema or is malformed, a non-callable handler, or a
                duplicate name when ``replace`` is false.
        """
        if not isinstance(name, str) or not TOOL_NAME_RE.match(name):
            raise ToolRegistryError("tool name must be 1-64 letters, digits, '_' or '-'")
        if name in self._tools and not replace:
            raise ToolRegistryError(f"tool '{name}' is already registered")
        if not isinstance(description, str) or not description.strip():
            raise ToolRegistryError(f"tool '{name}' needs a non-empty description")
        if len(description) > MAX_DESCRIPTION_LENGTH:
            raise ToolRegistryError(f"tool '{name}' description is longer than {MAX_DESCRIPTION_LENGTH} characters")
        if not callable(handler):
            raise ToolRegistryError(f"handler for tool '{name}' must be callable")
        if not isinstance(risk, RiskLevel):
            raise ToolRegistryError(f"tool '{name}' risk must be a RiskLevel")
        if not isinstance(input_schema, Mapping) or input_schema.get("type") != "object":
            raise ToolRegistryError(f"tool '{name}' input_schema must be an object schema with type 'object'")
        try:
            validator = SchemaValidator(input_schema)
        except SchemaDefinitionError as exc:
            raise ToolRegistryError(f"tool '{name}' has an invalid input_schema: {exc}") from exc

        spec = ToolSpec(
            name=name,
            description=description.strip(),
            input_schema=copy.deepcopy(dict(input_schema)),
            risk=risk,
            handler=handler,
        )
        self._tools[name] = spec
        self._validators[name] = validator
        logger.debug("registered tool %s (risk=%s)", name, risk.value)
        return spec

    def tool(
        self,
        name: str,
        description: str,
        input_schema: Mapping[str, Any],
        *,
        risk: RiskLevel = RiskLevel.LOW,
        replace: bool = False,
    ) -> Callable[[Handler], Handler]:
        """Decorator form of :meth:`register`. Returns the function unchanged."""

        def decorator(handler: Handler) -> Handler:
            self.register(name, description, input_schema, handler, risk=risk, replace=replace)
            return handler

        return decorator

    def unregister(self, name: str) -> bool:
        """Remove a tool. Returns False when it was not registered."""
        removed = self._tools.pop(name, None) is not None
        self._validators.pop(name, None)
        return removed

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError:
            raise UnknownToolError(name) from None

    def risk_of(self, name: str) -> RiskLevel:
        return self.get(name).risk

    def validate_input(self, name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Apply schema defaults and return the checked arguments.

        Raises:
            UnknownToolError: If ``name`` is not registered.
            ToolInputError: If the arguments do not satisfy the schema.
        """
        spec = self.get(name)
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, Mapping):
            raise ToolInputError(name, ["arguments: must be an object"])
        payload = _apply_defaults(spec.input_schema, arguments)
        errors = self._validators[name].errors(payload)
        if errors:
            raise ToolInputError(name, errors)
        return payload

    def invoke(self, name: str, arguments: Mapping[str, Any] | None = None) -> Any:
        """Validate ``arguments`` and call the tool's handler with the checked payload.

        Exceptions from the handler are wrapped in :class:`ToolExecutionError`.
        """
        payload = self.validate_input(name, arguments)
        handler = self._tools[name].handler
        try:
            return handler(payload)
        except ToolRegistryError:
            raise
        except Exception as exc:  # noqa: BLE001 - re-raised with context
            raise ToolExecutionError(name, exc) from exc

    def definitions(self) -> list[dict[str, Any]]:
        """Tools in Anthropic Messages API format, in registration order."""
        return [spec.definition() for spec in self._tools.values()]


def build_default_registry() -> ToolRegistry:
    """Registry preloaded with the offline text and arithmetic tools."""
    registry = ToolRegistry()
    text_schema = {
        "type": "object",
        "properties": {"text": {"type": "string", "maxLength": 100000}},
        "required": ["text"],
        "additionalProperties": False,
    }
    registry.register(
        "word_count",
        "Count the words in a piece of text.",
        text_schema,
        lambda args: word_count(args["text"]),
    )
    registry.register(
        "readability",
        "Compute the Flesch Reading Ease score of a piece of text (higher is easier to read).",
        text_schema,
        lambda args: flesch_reading_ease(args["text"]),
    )
    registry.register(
        "redact_emails",
        "Replace email addresses in text with a placeholder and report how many were replaced.",
        text_schema,
        lambda args: dict(zip(("text", "count"), redact_emails(args["text"]))),
        risk=RiskLevel.LOW,
    )
    registry.register(
        "slugify",
        "Turn a title into a lowercase, URL-friendly slug.",
        {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "max_length": {"type": "integer", "minimum": 1, "maximum": 200, "default": 80},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
        lambda args: slugify(args["text"], max_length=args["max_length"]),
    )
    registry.register(
        "diff_texts",
        "Show a unified diff between two versions of a text.",
        {
            "type": "object",
            "properties": {"old": {"type": "string"}, "new": {"type": "string"}},
            "required": ["old", "new"],
            "additionalProperties": False,
        },
        lambda args: unified_diff(args["old"], args["new"]),
    )
    registry.register(
        "calculate",
        "Evaluate an arithmetic expression. Supports + - * / // % ** and abs, min, max, round, "
        "sqrt, log, exp, sin, cos, tan, floor and ceil. Variable names are not allowed.",
        {
            "type": "object",
            "properties": {"expression": {"type": "string", "minLength": 1, "maxLength": 500}},
            "required": ["expression"],
            "additionalProperties": False,
        },
        lambda args: safe_eval(args["expression"]),
        risk=RiskLevel.LOW,
    )
    return registry
