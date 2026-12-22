"""Validator for a practical subset of JSON Schema.

Supported keywords: ``type`` (one name or a list), ``const``, ``enum``,
``required``, ``properties``, ``additionalProperties`` (bool or schema),
``minimum``, ``maximum``, ``minLength``, ``maxLength``, ``pattern``, ``items``,
``minItems`` and ``maxItems``. Boolean schemas ``true`` and ``false`` are
accepted. Unknown keywords are ignored, as the specification allows.

Errors are strings of the form ``/items/2/name: expected type string, got
integer``. The part before the colon is a JSON Pointer (RFC 6901) to the
offending value; the root is ``/``.

Two rules differ from Python's defaults: booleans are never numbers, and
``1`` and ``1.0`` are equal only when both are numeric.
"""

from __future__ import annotations

import copy
import logging
import math
import re
from typing import Any, Mapping

logger = logging.getLogger(__name__)

SCHEMA_TYPES = frozenset({"object", "array", "string", "integer", "number", "boolean", "null"})


class SchemaDefinitionError(ValueError):
    """The schema itself is malformed. ``problems`` lists each defect."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        super().__init__("invalid JSON schema: " + "; ".join(self.problems))


def _escape_token(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _pointer(path: str) -> str:
    return path if path else "/"


def _child(path: str, token: str | int) -> str:
    return f"{path}/{_escape_token(str(token))}"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_integer(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value) and value.is_integer()


def _matches_type(value: Any, type_name: str) -> bool:
    if type_name == "object":
        return isinstance(value, dict)
    if type_name == "array":
        return isinstance(value, list)
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "boolean":
        return isinstance(value, bool)
    if type_name == "null":
        return value is None
    if type_name == "integer":
        return _is_integer(value)
    if type_name == "number":
        return _is_number(value) and math.isfinite(value)
    return False


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, Mapping):
        return "object"
    return type(value).__name__


def json_equal(left: Any, right: Any) -> bool:
    """Structural equality that treats booleans and numbers as different kinds."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if _is_number(left) and _is_number(right):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return set(left) == set(right) and all(json_equal(left[key], right[key]) for key in left)
    if left is None or right is None:
        return left is None and right is None
    return type(left) is type(right) and left == right


def check_schema(schema: Any, path: str = "") -> list[str]:
    """Return every definition problem in ``schema``; an empty list means it is usable."""
    if isinstance(schema, bool):
        return []
    if not isinstance(schema, Mapping):
        return [f"{_pointer(path)}: schema must be an object or a boolean"]
    problems: list[str] = []
    declared = schema.get("type")
    if declared is not None:
        names = [declared] if isinstance(declared, str) else declared
        if not isinstance(names, list) or not names or not all(
            isinstance(name, str) and name in SCHEMA_TYPES for name in names
        ):
            problems.append(f"{_child(path, 'type')}: must be a known type name or a non-empty list of them")
    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        problems.append(f"{_child(path, 'enum')}: must be a non-empty list")
    required = schema.get("required")
    if required is not None and (
        not isinstance(required, list) or not all(isinstance(name, str) for name in required)
    ):
        problems.append(f"{_child(path, 'required')}: must be a list of property names")
    for keyword in ("minimum", "maximum"):
        if keyword in schema and not _is_number(schema[keyword]):
            problems.append(f"{_child(path, keyword)}: must be a number")
    for keyword in ("minLength", "maxLength", "minItems", "maxItems"):
        if keyword in schema and (
            isinstance(schema[keyword], bool) or not isinstance(schema[keyword], int) or schema[keyword] < 0
        ):
            problems.append(f"{_child(path, keyword)}: must be a non-negative integer")
    if "pattern" in schema:
        try:
            re.compile(schema["pattern"])
        except (re.error, TypeError) as exc:
            problems.append(f"{_child(path, 'pattern')}: invalid regular expression ({exc})")
    properties = schema.get("properties")
    if properties is not None:
        if not isinstance(properties, Mapping):
            problems.append(f"{_child(path, 'properties')}: must be an object")
        else:
            for name, sub in properties.items():
                problems.extend(check_schema(sub, _child(_child(path, "properties"), name)))
    additional = schema.get("additionalProperties")
    if additional is not None and not isinstance(additional, bool):
        problems.extend(check_schema(additional, _child(path, "additionalProperties")))
    if "items" in schema:
        problems.extend(check_schema(schema["items"], _child(path, "items")))
    return problems


class SchemaValidator:
    """A schema checked once at construction and reused for many instances."""

    def __init__(self, schema: Mapping[str, Any] | bool) -> None:
        problems = check_schema(schema)
        if problems:
            raise SchemaDefinitionError(problems)
        self._schema: Any = copy.deepcopy(schema)

    @property
    def schema(self) -> Any:
        return copy.deepcopy(self._schema)

    def errors(self, instance: Any) -> list[str]:
        """All validation errors for ``instance``; empty when it is valid."""
        collected: list[str] = []
        _validate(instance, self._schema, "", collected)
        return collected

    def is_valid(self, instance: Any) -> bool:
        return not self.errors(instance)


def validate(instance: Any, schema: Mapping[str, Any] | bool) -> list[str]:
    """Validate ``instance`` against ``schema`` and return the error strings.

    Raises:
        SchemaDefinitionError: If the schema itself is malformed.
    """
    return SchemaValidator(schema).errors(instance)


def _validate(value: Any, schema: Any, path: str, errors: list[str]) -> None:
    if schema is True:
        return
    if schema is False:
        errors.append(f"{_pointer(path)}: no value is allowed here")
        return
    declared = schema.get("type")
    if declared is not None:
        names = [declared] if isinstance(declared, str) else list(declared)
        if not any(_matches_type(value, name) for name in names):
            expected = " or ".join(names)
            errors.append(f"{_pointer(path)}: expected type {expected}, got {_type_name(value)}")
            return
    if "const" in schema and not json_equal(value, schema["const"]):
        errors.append(f"{_pointer(path)}: must equal {schema['const']!r}")
    if "enum" in schema and not any(json_equal(value, option) for option in schema["enum"]):
        errors.append(f"{_pointer(path)}: must be one of {schema['enum']!r}")
    if isinstance(value, str):
        _check_string(value, schema, path, errors)
    elif _is_number(value):
        _check_number(value, schema, path, errors)
    elif isinstance(value, list):
        _check_array(value, schema, path, errors)
    elif isinstance(value, Mapping):
        _check_object(value, schema, path, errors)


def _check_string(value: str, schema: Mapping[str, Any], path: str, errors: list[str]) -> None:
    if "minLength" in schema and len(value) < schema["minLength"]:
        errors.append(f"{_pointer(path)}: must be at least {schema['minLength']} characters long")
    if "maxLength" in schema and len(value) > schema["maxLength"]:
        errors.append(f"{_pointer(path)}: must be at most {schema['maxLength']} characters long")
    if "pattern" in schema and re.search(schema["pattern"], value) is None:
        errors.append(f"{_pointer(path)}: does not match pattern {schema['pattern']!r}")


def _check_number(value: float, schema: Mapping[str, Any], path: str, errors: list[str]) -> None:
    if "minimum" in schema and value < schema["minimum"]:
        errors.append(f"{_pointer(path)}: must be greater than or equal to {schema['minimum']}")
    if "maximum" in schema and value > schema["maximum"]:
        errors.append(f"{_pointer(path)}: must be less than or equal to {schema['maximum']}")


def _check_array(value: list[Any], schema: Mapping[str, Any], path: str, errors: list[str]) -> None:
    if "minItems" in schema and len(value) < schema["minItems"]:
        errors.append(f"{_pointer(path)}: must contain at least {schema['minItems']} items")
    if "maxItems" in schema and len(value) > schema["maxItems"]:
        errors.append(f"{_pointer(path)}: must contain at most {schema['maxItems']} items")
    items = schema.get("items")
    if items is None:
        return
    for position, item in enumerate(value):
        _validate(item, items, _child(path, position), errors)


def _check_object(value: Mapping[str, Any], schema: Mapping[str, Any], path: str, errors: list[str]) -> None:
    for name in schema.get("required", []):
        if name not in value:
            errors.append(f"{_child(path, name)}: required property is missing")
    properties: Mapping[str, Any] = schema.get("properties", {})
    additional = schema.get("additionalProperties", True)
    for name, item in value.items():
        if name in properties:
            _validate(item, properties[name], _child(path, name), errors)
        elif additional is False:
            errors.append(f"{_child(path, name)}: additional property is not allowed")
        elif additional is not True:
            _validate(item, additional, _child(path, name), errors)
