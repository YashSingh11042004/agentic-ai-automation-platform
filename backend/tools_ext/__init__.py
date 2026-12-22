"""Offline tool support: JSON Schema validation, safe arithmetic, text utilities and a tool registry."""

from tools_ext.json_schema import SchemaDefinitionError, SchemaValidator, check_schema, validate
from tools_ext.registry import (
    ToolExecutionError,
    ToolInputError,
    ToolRegistry,
    ToolRegistryError,
    ToolSpec,
    UnknownToolError,
    build_default_registry,
)
from tools_ext.safe_eval import (
    ExpressionSyntaxError,
    SafeEvalError,
    UnsafeExpressionError,
    safe_eval,
)
from tools_ext.text_tools import (
    count_syllables,
    flesch_reading_ease,
    normalize_whitespace,
    redact_emails,
    sentence_count,
    slugify,
    truncate_words,
    unified_diff,
    word_count,
)

__all__ = [
    "ExpressionSyntaxError",
    "SafeEvalError",
    "SchemaDefinitionError",
    "SchemaValidator",
    "ToolExecutionError",
    "ToolInputError",
    "ToolRegistry",
    "ToolRegistryError",
    "ToolSpec",
    "UnknownToolError",
    "UnsafeExpressionError",
    "build_default_registry",
    "check_schema",
    "count_syllables",
    "flesch_reading_ease",
    "normalize_whitespace",
    "redact_emails",
    "safe_eval",
    "sentence_count",
    "slugify",
    "truncate_words",
    "unified_diff",
    "validate",
    "word_count",
]
