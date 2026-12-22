"""Tests for backend/tools_ext: JSON Schema validator, safe evaluator, text tools and tool registry."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from policies.rules import RiskLevel  # noqa: E402
from tools_ext.json_schema import (  # noqa: E402
    SchemaDefinitionError,
    SchemaValidator,
    check_schema,
    json_equal,
    validate,
)
from tools_ext.registry import (  # noqa: E402
    ToolExecutionError,
    ToolInputError,
    ToolRegistry,
    ToolRegistryError,
    UnknownToolError,
    build_default_registry,
)
from tools_ext.safe_eval import (  # noqa: E402
    ExpressionSyntaxError,
    SafeEvalError,
    UnsafeExpressionError,
    safe_eval,
)
from tools_ext.text_tools import (  # noqa: E402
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

# ---------------------------------------------------------------- JSON Schema


def test_integer_number_and_boolean_types_are_kept_apart():
    assert validate(3, {"type": "integer"}) == []
    assert validate(3.0, {"type": "integer"}) == []
    assert validate(3.5, {"type": "integer"}) == ["/: expected type integer, got number"]
    assert validate(True, {"type": "integer"}) == ["/: expected type integer, got boolean"]
    assert validate(True, {"type": "number"}) == ["/: expected type number, got boolean"]
    assert validate(None, {"type": "null"}) == []
    assert validate("x", {"type": ["integer", "string"]}) == []
    assert validate([], {"type": "object"}) == ["/: expected type object, got array"]


def test_required_properties_and_nested_pointer_paths():
    schema = {
        "type": "object",
        "properties": {
            "user": {
                "type": "object",
                "properties": {"age": {"type": "integer", "minimum": 0}},
                "required": ["age"],
            }
        },
        "required": ["user"],
        "additionalProperties": False,
    }
    assert validate({}, schema) == ["/user: required property is missing"]
    assert validate({"user": {}}, schema) == ["/user/age: required property is missing"]
    assert validate({"user": {"age": -1}, "extra": 1}, schema) == [
        "/user/age: must be greater than or equal to 0",
        "/extra: additional property is not allowed",
    ]
    assert validate({"user": {"age": 30}}, schema) == []


def test_additional_properties_schema_and_pointer_escaping():
    assert validate({"a": 1, "b": "x"}, {"type": "object", "additionalProperties": {"type": "integer"}}) == [
        "/b: expected type integer, got string"
    ]
    schema = {
        "type": "object",
        "properties": {"a/b": {"type": "object", "properties": {"c~d": {"type": "integer"}}}},
    }
    assert validate({"a/b": {"c~d": "x"}}, schema) == ["/a~1b/c~0d: expected type integer, got string"]


def test_enum_const_and_json_equality_rules():
    assert validate(1, {"enum": [1, 2]}) == []
    assert validate(True, {"enum": [1, 2]}) == ["/: must be one of [1, 2]"]
    assert validate(1.0, {"const": 1}) == []
    assert validate(True, {"const": 1}) == ["/: must equal 1"]
    assert json_equal([1, {"a": 1.0}], [1.0, {"a": 1}])
    assert not json_equal(1, True)
    assert not json_equal(None, 0)


def test_string_length_and_pattern_rules():
    assert validate("ab", {"type": "string", "minLength": 3}) == ["/: must be at least 3 characters long"]
    assert validate("abcd", {"type": "string", "maxLength": 3}) == ["/: must be at most 3 characters long"]
    assert validate("A1", {"type": "string", "pattern": "^[a-z]+$"}) == ["/: does not match pattern '^[a-z]+$'"]
    assert validate("abc", {"type": "string", "pattern": "^[a-z]+$"}) == []


def test_array_items_and_size_rules():
    schema = {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 3}
    assert validate([1, "x", 3], schema) == ["/1: expected type integer, got string"]
    assert validate([], schema) == ["/: must contain at least 1 items"]
    assert validate([1, 2, 3, 4], schema) == ["/: must contain at most 3 items"]
    nested = {"type": "array", "items": {"type": "array", "items": {"type": "string"}}}
    assert validate([["a"], [1]], nested) == ["/1/0: expected type string, got integer"]


def test_numeric_bounds_are_inclusive():
    schema = {"type": "number", "minimum": 0, "maximum": 10}
    assert validate(0, schema) == []
    assert validate(10, schema) == []
    assert validate(-0.5, schema) == ["/: must be greater than or equal to 0"]
    assert validate(10.5, schema) == ["/: must be less than or equal to 10"]


def test_boolean_schemas_and_unknown_keywords():
    assert validate(5, True) == []
    assert validate(5, False) == ["/: no value is allowed here"]
    assert validate(1, {"type": "integer", "x-custom-hint": 5}) == []


def test_malformed_schemas_are_reported_with_their_location():
    problems = check_schema({
        "type": "strange",
        "enum": [],
        "pattern": "(",
        "minimum": "1",
        "maxLength": -1,
        "required": "a",
        "properties": {"x": {"type": "nope"}},
    })
    joined = " | ".join(problems)
    assert "/type: must be a known type name" in joined
    assert "/enum: must be a non-empty list" in joined
    assert "/pattern: invalid regular expression" in joined
    assert "/minimum: must be a number" in joined
    assert "/maxLength: must be a non-negative integer" in joined
    assert "/required: must be a list of property names" in joined
    assert "/properties/x/type: must be a known type name" in joined
    with pytest.raises(SchemaDefinitionError) as info:
        validate(1, "string")  # type: ignore[arg-type]
    assert info.value.problems == ["/: schema must be an object or a boolean"]


def test_validator_object_reuses_checked_schema_and_returns_copies():
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    validator = SchemaValidator(schema)
    assert validator.is_valid({"n": 1})
    assert not validator.is_valid({"n": "1"})
    copied = validator.schema
    copied["required"].append("other")
    assert validator.errors({"n": 1}) == []
    schema["required"].append("late")
    assert validator.errors({"n": 1}) == []


# ---------------------------------------------------------------- safe_eval


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("1 + 2 * 3", 7),
        ("(1 + 2) * 3", 9),
        ("2 ** 3 ** 2", 512),
        ("-2 ** 2", -4),
        ("7 // 2", 3),
        ("-7 // 2", -4),
        ("7 % 3", 1),
        ("7 / 2", 3.5),
        ("+5", 5),
        ("10 ** 20", 10**20),
        ("2 ** -2", 0.25),
        ("  3 * (4 - 1)  ", 9),
    ],
)
def test_arithmetic_results(expression, expected):
    assert safe_eval(expression) == expected


def test_whitelisted_functions_evaluate():
    assert safe_eval("sqrt(16) + abs(-3)") == 7.0
    assert safe_eval("max(1, 9, 4) - min(3, 2)") == 7
    assert safe_eval("round(2.567, 2)") == 2.57
    assert safe_eval("floor(2.7) + ceil(2.1)") == 5
    assert safe_eval("log(8, 2)") == pytest.approx(3.0)
    assert safe_eval("exp(0)") == 1.0
    assert safe_eval("sin(0) + cos(0)") == 1.0
    assert safe_eval("tan(0)") == 0.0


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo hi')",
        "eval('1')",
        "exec('1')",
        "open('secrets.txt')",
        "foo(1)",
        "().__class__",
        "'abc'",
        "True",
        "None",
        "1j",
        "x + 1",
        "pi * 2",
        "[1, 2][0]",
        "{'a': 1}",
        "1 < 2",
        "1 if 2 else 3",
        "2 and 3",
        "(lambda: 1)()",
        "[n for n in range(3)]",
        "min(1, 2)(3)",
        "sqrt(x=4)",
        "max(key=abs, *[1])",
        "sqrt(1, 2)",
        "round()",
        "f'{1}'",
        "a.b",
    ],
)
def test_unsafe_constructs_are_rejected(expression):
    with pytest.raises(UnsafeExpressionError):
        safe_eval(expression)


def test_attribute_and_name_errors_are_specific():
    with pytest.raises(UnsafeExpressionError, match="attribute access"):
        safe_eval("().__class__")
    with pytest.raises(UnsafeExpressionError, match="names are not allowed: 'pi'"):
        safe_eval("pi")
    with pytest.raises(UnsafeExpressionError, match="function 'eval' is not allowed"):
        safe_eval("eval('1')")


def test_deeply_nested_parentheses_fail_to_parse_cleanly():
    nested = "(" * 210 + "1" + ")" * 210
    with pytest.raises(ExpressionSyntaxError):
        safe_eval(nested)


@pytest.mark.parametrize("expression", ["1 +", "", "   ", "2 +* 3", "1 2"])
def test_syntax_and_parse_problems_raise_syntax_error(expression):
    with pytest.raises(ExpressionSyntaxError):
        safe_eval(expression)
    assert issubclass(ExpressionSyntaxError, SafeEvalError)


def test_resource_limits_stop_runaway_expressions():
    with pytest.raises(UnsafeExpressionError, match="exponent 101"):
        safe_eval("2 ** 101")
    assert safe_eval("2 ** 101", max_exponent=200) == 2**101
    with pytest.raises(UnsafeExpressionError, match="exponent"):
        safe_eval("9 ** 9 ** 9")
    with pytest.raises(UnsafeExpressionError, match="bits"):
        safe_eval("(10 ** 50) ** 80")
    with pytest.raises(UnsafeExpressionError, match="longer than 500"):
        safe_eval("1" * 501)
    with pytest.raises(UnsafeExpressionError, match="too complex"):
        safe_eval("+".join(["1"] * 200))


def test_runtime_errors_are_wrapped_in_safe_eval_error():
    with pytest.raises(SafeEvalError, match="division by zero"):
        safe_eval("1 / 0")
    with pytest.raises(SafeEvalError, match="division by zero"):
        safe_eval("1 // 0")
    with pytest.raises(SafeEvalError, match="division by zero"):
        safe_eval("1 % 0")
    with pytest.raises(SafeEvalError, match="division by zero"):
        safe_eval("0 ** -1")
    with pytest.raises(SafeEvalError, match="not a real number"):
        safe_eval("(-8) ** 0.5")
    with pytest.raises(SafeEvalError, match="not a finite number"):
        safe_eval("1e300 * 1e300")
    with pytest.raises(SafeEvalError, match="sqrt"):
        safe_eval("sqrt(-1)")
    with pytest.raises(SafeEvalError, match="exp"):
        safe_eval("exp(1000)")


def test_argument_type_validation():
    with pytest.raises(TypeError):
        safe_eval(5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        safe_eval("1", max_exponent=-1)


# ---------------------------------------------------------------- text tools


def test_word_count_treats_contractions_and_hyphens_as_single_words():
    assert word_count("Don't stop - well-known fact, 42!") == 5
    assert word_count("") == 0
    with pytest.raises(TypeError):
        word_count(5)  # type: ignore[arg-type]


def test_sentence_and_syllable_counting():
    assert sentence_count("One. Two! Three? Four") == 4
    assert sentence_count("") == 0
    assert sentence_count("...") == 0
    assert count_syllables("make") == 1
    assert count_syllables("table") == 2
    assert count_syllables("the") == 1
    assert count_syllables("rhythm") == 1
    assert count_syllables("123") == 0


def test_flesch_score_orders_easy_text_above_dense_text():
    easy = flesch_reading_ease("The cat sat on the mat. It was happy.")
    dense = flesch_reading_ease(
        "Notwithstanding considerable extraordinary bureaucratic obstructions, implementation proceeded."
    )
    assert easy == pytest.approx(108.27, abs=0.01)
    assert easy > dense
    with pytest.raises(ValueError, match="no words"):
        flesch_reading_ease("!!! ...")


def test_slugify_folds_accents_and_respects_word_boundaries():
    assert slugify("Café déjà vu: the best of 2026!!") == "cafe-deja-vu-the-best-of-2026"
    assert slugify("   ") == "item"
    assert slugify("!!!", default="untitled") == "untitled"
    assert slugify("alpha beta gamma delta", max_length=12) == "alpha-beta"
    assert slugify("alpha beta gamma", max_length=10) == "alpha-beta"
    assert slugify("abcdefghijklmnop", max_length=5) == "abcde"
    assert slugify("one two", separator="_") == "one_two"
    with pytest.raises(ValueError):
        slugify("x", max_length=0)
    with pytest.raises(ValueError):
        slugify("x", separator="  ")


def test_unified_diff_shows_changes_and_is_empty_for_identical_texts():
    diff = unified_diff("a\nb\nc\n", "a\nB\nc\n", from_name="old", to_name="new")
    assert diff.startswith("--- old\n+++ new\n")
    assert "-b\n" in diff and "+B\n" in diff
    assert unified_diff("same", "same") == ""
    with pytest.raises(ValueError):
        unified_diff("a", "b", context=-1)


def test_redact_emails_counts_replacements():
    text, count = redact_emails("Mail ann@example.com or bob.smith+x@mail.co.uk now")
    assert text == "Mail [REDACTED_EMAIL] or [REDACTED_EMAIL] now"
    assert count == 2
    assert redact_emails("no emails here", replacement="X") == ("no emails here", 0)
    with pytest.raises(TypeError):
        redact_emails("x", replacement=None)  # type: ignore[arg-type]


def test_truncate_and_normalize_whitespace():
    assert truncate_words("one two three four", 2) == "one two..."
    assert truncate_words("one two three four", 10) == "one two three four"
    assert truncate_words("one two", 1, ellipsis="") == "one"
    with pytest.raises(ValueError):
        truncate_words("x", 0)
    assert normalize_whitespace("  a   b \n\n  c\t\n\n") == "a b\n\nc"
    assert normalize_whitespace("\n\nx") == "x"


# ---------------------------------------------------------------- registry


def _search_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "limit": {"type": "integer", "minimum": 1, "default": 3},
        },
        "required": ["query"],
    }


def test_register_export_and_invoke_with_schema_defaults():
    registry = ToolRegistry()
    seen: dict = {}

    def handler(args):
        seen.update(args)
        return args["query"].upper()

    registry.register("search", "Search things", _search_schema(), handler, risk=RiskLevel.MEDIUM)
    assert registry.invoke("search", {"query": "abc"}) == "ABC"
    assert seen == {"query": "abc", "limit": 3}
    assert registry.names == ["search"]
    assert "search" in registry and len(registry) == 1
    assert registry.risk_of("search") is RiskLevel.MEDIUM

    definitions = registry.definitions()
    assert definitions == [{"name": "search", "description": "Search things", "input_schema": _search_schema()}]
    definitions[0]["input_schema"]["required"].append("tampered")
    assert registry.definitions()[0]["input_schema"]["required"] == ["query"]
    json.dumps(definitions)


def test_invalid_input_reports_every_schema_error():
    registry = ToolRegistry()
    registry.register("search", "Search", _search_schema(), lambda args: args)
    with pytest.raises(ToolInputError) as info:
        registry.invoke("search", {"query": 5, "limit": 0})
    assert info.value.name == "search"
    assert info.value.errors == [
        "/query: expected type string, got integer",
        "/limit: must be greater than or equal to 1",
    ]
    with pytest.raises(ToolInputError, match="arguments: must be an object"):
        registry.invoke("search", ["not", "a", "dict"])
    with pytest.raises(UnknownToolError):
        registry.invoke("missing", {})


def test_validate_input_returns_payload_with_defaults_applied():
    registry = ToolRegistry()
    registry.register("search", "Search", _search_schema(), lambda args: args)
    assert registry.validate_input("search", {"query": "q"}) == {"query": "q", "limit": 3}


def test_registration_rejects_bad_definitions():
    registry = ToolRegistry()

    def handler(args):
        return args

    schema = _search_schema()
    registry.register("ok", "fine", schema, handler)
    with pytest.raises(ToolRegistryError, match="already registered"):
        registry.register("ok", "fine", schema, handler)
    assert registry.register("ok", "replaced", schema, handler, replace=True).description == "replaced"
    cases = [
        ("bad name", "desc", schema, handler, "tool name"),
        ("", "desc", schema, handler, "tool name"),
        ("x" * 65, "desc", schema, handler, "tool name"),
        ("noDesc", "   ", schema, handler, "non-empty description"),
        ("longDesc", "d" * 1025, schema, handler, "longer than 1024"),
        ("notCallable", "desc", schema, "nope", "must be callable"),
        ("arrayRoot", "desc", {"type": "array"}, handler, "object schema"),
        ("badSchema", "desc", {"type": "object", "properties": {"a": {"type": "weird"}}}, handler, "invalid input_schema"),
        ("badRisk", "desc", schema, handler, "RiskLevel"),
    ]
    for name, description, input_schema, func, fragment in cases:
        risk = "low" if name == "badRisk" else RiskLevel.LOW
        with pytest.raises(ToolRegistryError, match=fragment):
            registry.register(name, description, input_schema, func, risk=risk)


def test_handler_exceptions_are_wrapped_with_context():
    registry = ToolRegistry()

    def broken(args):
        raise RuntimeError("database is down")

    registry.register("db", "Query db", {"type": "object"}, broken)
    with pytest.raises(ToolExecutionError) as info:
        registry.invoke("db", {})
    assert info.value.name == "db"
    assert isinstance(info.value.__cause__, RuntimeError)
    assert "database is down" in str(info.value)


def test_decorator_registration_unregister_and_risk_defaults():
    registry = ToolRegistry()

    @registry.tool("echo", "Echo a message", {"type": "object", "properties": {"msg": {"type": "string"}},
                                              "required": ["msg"]})
    def echo(args):
        return args["msg"]

    assert echo({"msg": "direct"}) == "direct"
    assert registry.invoke("echo", {"msg": "hi"}) == "hi"
    assert registry.risk_of("echo") is RiskLevel.LOW
    assert registry.unregister("echo") is True
    assert registry.unregister("echo") is False
    with pytest.raises(UnknownToolError):
        registry.get("echo")


def test_default_registry_tools_work_offline():
    registry = build_default_registry()
    assert {"word_count", "readability", "redact_emails", "slugify", "diff_texts", "calculate"} <= set(
        registry.names
    )
    assert registry.invoke("word_count", {"text": "one two three"}) == 3
    assert registry.invoke("calculate", {"expression": "2 + 3 * 4"}) == 14
    assert registry.invoke("slugify", {"text": "Hello World", "max_length": 5}) == "hello"
    assert registry.invoke("redact_emails", {"text": "a@b.io"}) == {"text": "[REDACTED_EMAIL]", "count": 1}
    assert registry.invoke("diff_texts", {"old": "x", "new": "x"}) == ""
    assert registry.invoke("readability", {"text": "Short words. Easy read."}) > 50


def test_default_registry_rejects_unsafe_or_invalid_calls():
    registry = build_default_registry()
    with pytest.raises(ToolExecutionError) as info:
        registry.invoke("calculate", {"expression": "__import__('os')"})
    assert isinstance(info.value.__cause__, UnsafeExpressionError)
    with pytest.raises(ToolExecutionError) as empty:
        registry.invoke("readability", {"text": "..."})
    assert isinstance(empty.value.__cause__, ValueError)
    with pytest.raises(ToolInputError):
        registry.invoke("calculate", {"expression": "1 + 1", "extra": True})
    with pytest.raises(ToolInputError):
        registry.invoke("slugify", {"text": "x", "max_length": 500})
    for definition in registry.definitions():
        assert definition["input_schema"]["type"] == "object"
        assert check_schema(definition["input_schema"]) == []
