"""Tests for backend/policies: rule loading, predicates, decision engine, rate limits and audit chain."""

import dataclasses
import json
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from policies.audit import GENESIS_HASH, AuditLog, AuditTamperError, _digest  # noqa: E402
from policies.engine import (  # noqa: E402
    PolicyEngine,
    ProposedAction,
    RateLimit,
    SlidingWindowRateLimiter,
)
from policies.rules import (  # noqa: E402
    Decision,
    RiskLevel,
    Rule,
    RuleValidationError,
    load_rules,
)


class FakeClock:
    """Manually advanced monotonic-style clock."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def _predicate(spec: dict):
    return load_rules([{"id": "p", "predicates": [spec]}])[0].predicates[0]


ARGS = {
    "path": "/etc/passwd",
    "count": 5,
    "tags": ["a", "b"],
    "options": {"recursive": True},
    "flag": False,
    "name": "report.pdf",
}


# ---------------------------------------------------------------- rule loading


def test_load_rules_applies_defaults_and_derives_decision_from_risk():
    rules = load_rules([
        {"id": "read-only", "tools": "file_read"},
        {"id": "wipe", "tools": ["disk_*", "format"], "risk": "HIGH"},
        {"id": "tidy", "decision": "deny", "risk": "critical", "priority": 1, "reason": "no"},
    ])
    read_only, wipe, tidy = rules
    assert read_only.decision is Decision.ALLOW and read_only.risk is RiskLevel.LOW
    assert read_only.tools == ("file_read",)
    assert read_only.priority == 100 and read_only.enabled
    assert wipe.decision is Decision.REQUIRE_APPROVAL and wipe.risk is RiskLevel.HIGH
    assert wipe.tools == ("disk_*", "format")
    assert tidy.decision is Decision.DENY and tidy.reason == "no"
    assert load_rules([]) == []


def test_validation_errors_name_each_bad_field():
    specs = [
        {"tools": "x"},
        {"id": "b", "risk": "extreme"},
        {"id": "c", "decision": "maybe"},
        {"id": "d", "predicates": [{"path": "a", "op": "contains_all", "value": 1}]},
        {"id": "e", "predicates": [{"path": "a", "op": "regex", "value": "(["}]},
        {"id": "f", "predicates": [{"path": "a", "op": "greater_than", "value": "10"}]},
        {"id": "g", "predicates": [{"path": "a", "op": "equals"}]},
        {"id": "h", "tools": []},
        {"id": "i", "surprise": True},
        {"id": "j", "priority": "high"},
        {"id": "dup"},
        {"id": "dup"},
        {"id": "lst", "predicates": "not a list"},
    ]
    with pytest.raises(RuleValidationError) as info:
        load_rules(specs)
    errors = info.value.errors
    expected_fragments = [
        "rules[0].id: required",
        "rules[1].risk: must be one of low, medium, high, critical",
        "rules[2].decision: must be one of allow, require_approval, deny",
        "rules[3].predicates[0].op: unknown operator 'contains_all'",
        "rules[4].predicates[0].value: invalid regular expression",
        "rules[5].predicates[0].value: must be a finite number for operator 'greater_than'",
        "rules[6].predicates[0].value: required for operator 'equals'",
        "rules[7].tools: must be a glob string",
        "rules[8].surprise: unknown field",
        "rules[9].priority: must be an integer",
        "rules[11].id: duplicate rule id 'dup' (first defined at rules[10])",
        "rules[12].predicates: must be a list",
    ]
    for fragment in expected_fragments:
        assert any(fragment in error for error in errors), fragment
    assert "invalid policy rules" in str(info.value)


def test_load_rules_rejects_non_list_input_and_bad_predicate_shapes():
    with pytest.raises(RuleValidationError, match="rules: must be a list"):
        load_rules({"id": "x"})  # type: ignore[arg-type]
    with pytest.raises(RuleValidationError) as info:
        load_rules([{"id": "ok", "predicates": [{"path": "", "op": "exists", "value": True}, "oops"]}])
    assert any("predicates[0].path" in error for error in info.value.errors)
    assert any("predicates[1]: must be an object" in error for error in info.value.errors)
    with pytest.raises(RuleValidationError) as info:
        load_rules([{"id": "ok", "predicates": [{"path": "a", "op": "exists", "value": "yes"}]}])
    assert "must be true or false" in info.value.errors[0]


# ---------------------------------------------------------------- predicates


@pytest.mark.parametrize(
    "spec, expected",
    [
        ({"path": "flag", "op": "equals", "value": 0}, False),
        ({"path": "options.recursive", "op": "equals", "value": True}, True),
        ({"path": "count", "op": "not_equals", "value": 6}, True),
        ({"path": "tags", "op": "contains", "value": "a"}, True),
        ({"path": "tags", "op": "not_contains", "value": "z"}, True),
        ({"path": "name", "op": "contains", "value": ".pdf"}, True),
        ({"path": "name", "op": "not_contains", "value": ".zip"}, True),
        ({"path": "count", "op": "contains", "value": 5}, False),
        ({"path": "count", "op": "not_contains", "value": 5}, False),
        ({"path": "count", "op": "in", "value": [1, 5]}, True),
        ({"path": "path", "op": "in", "value": ["x"]}, False),
        ({"path": "count", "op": "greater_than", "value": 4}, True),
        ({"path": "count", "op": "less_or_equal", "value": 5}, True),
        ({"path": "count", "op": "greater_or_equal", "value": 6}, False),
        ({"path": "count", "op": "less_than", "value": 5}, False),
        ({"path": "name", "op": "greater_than", "value": 1}, False),
        ({"path": "flag", "op": "greater_than", "value": -1}, False),
        ({"path": "path", "op": "regex", "value": "^/etc/"}, True),
        ({"path": "count", "op": "regex", "value": "5"}, False),
        ({"path": "path", "op": "exists", "value": True}, True),
        ({"path": "missing", "op": "exists", "value": False}, True),
        ({"path": "missing", "op": "exists", "value": True}, False),
        ({"path": "missing", "op": "equals", "value": None}, False),
        ({"path": "missing", "op": "not_equals", "value": 1}, False),
        ({"path": "options.absent.deeper", "op": "equals", "value": 1}, False),
    ],
)
def test_predicate_operators(spec, expected):
    assert _predicate(spec).evaluate(ARGS) is expected


def test_predicates_compare_json_values_strictly():
    assert _predicate({"path": "value", "op": "equals", "value": [1, 2]}).evaluate({"value": [1, 2.0]})
    assert not _predicate({"path": "value", "op": "equals", "value": [1, 2]}).evaluate({"value": [2, 1]})
    assert not _predicate({"path": "value", "op": "equals", "value": None}).evaluate({"value": 0})
    assert _predicate({"path": "value", "op": "equals", "value": None}).evaluate({"value": None})


def test_rule_matching_uses_globs_and_respects_enabled_flag():
    rule = load_rules([{"id": "files", "tools": "file_*"}])[0]
    assert rule.applies_to("file_read") and not rule.applies_to("shell")
    disabled = load_rules([{"id": "off", "tools": "*", "enabled": False}])[0]
    assert isinstance(disabled, Rule)
    assert not disabled.matches("anything", {})
    assert rule.matches("file_write", {})


# ---------------------------------------------------------------- rate limiter


def test_sliding_window_boundary_is_exactly_the_window_length():
    clock = FakeClock(0.0)
    limiter = SlidingWindowRateLimiter(clock)
    limit = RateLimit(max_calls=2, window_seconds=10)
    assert limiter.try_acquire("tool", limit)
    assert limiter.try_acquire("tool", limit)
    assert not limiter.try_acquire("tool", limit)
    assert limiter.remaining("tool", limit) == 0
    clock.now = 9.999
    assert not limiter.try_acquire("tool", limit)
    assert limiter.retry_after("tool", limit) == pytest.approx(0.001)
    clock.now = 10.0
    assert limiter.remaining("tool", limit) == 2
    assert limiter.retry_after("tool", limit) == 0.0
    assert limiter.try_acquire("tool", limit)


def test_refused_calls_are_not_recorded_and_reset_clears_state():
    clock = FakeClock(0.0)
    limiter = SlidingWindowRateLimiter(clock)
    limit = RateLimit(max_calls=1, window_seconds=5)
    assert limiter.try_acquire("a", limit)
    for _ in range(3):
        assert not limiter.try_acquire("a", limit)
    clock.now = 5.0
    assert limiter.remaining("a", limit) == 1
    assert limiter.try_acquire("b", limit)
    limiter.reset("a")
    assert limiter.remaining("a", limit) == 1
    limiter.reset()
    assert limiter.remaining("b", limit) == 1


@pytest.mark.parametrize("kwargs", [{"max_calls": 0, "window_seconds": 1}, {"max_calls": 1, "window_seconds": 0},
                                    {"max_calls": True, "window_seconds": 1}, {"max_calls": 1, "window_seconds": float("inf")}])
def test_rate_limit_validation(kwargs):
    with pytest.raises(ValueError):
        RateLimit(**kwargs)


# ---------------------------------------------------------------- engine


def test_highest_priority_rule_wins_and_file_order_breaks_ties():
    engine = PolicyEngine(load_rules([
        {"id": "broad", "tools": "shell", "decision": "allow", "priority": 50},
        {"id": "destructive", "tools": "shell", "priority": 10, "decision": "deny", "risk": "critical",
         "predicates": [{"path": "cmd", "op": "contains", "value": "rm -rf"}], "reason": "destructive"},
        {"id": "tie-first", "tools": "tool_x", "decision": "allow", "priority": 5},
        {"id": "tie-second", "tools": "tool_x", "decision": "deny", "priority": 5},
    ]))
    blocked = engine.evaluate(ProposedAction("shell", {"cmd": "rm -rf /"}))
    assert blocked.denied and blocked.matched_rule == "destructive"
    assert blocked.risk is RiskLevel.CRITICAL
    assert "destructive" in blocked.reasons
    assert "action is denied by policy" in blocked.reasons

    allowed = engine.evaluate(ProposedAction("shell", {"cmd": "ls"}))
    assert allowed.allowed and allowed.matched_rule == "broad"
    assert engine.evaluate(ProposedAction("tool_x")).matched_rule == "tie-first"
    assert [rule.id for rule in engine.rules] == ["tie-first", "tie-second", "destructive", "broad"]


def test_unmatched_tools_fail_closed_by_default():
    engine = PolicyEngine(load_rules([{"id": "only", "tools": "read_*", "decision": "allow"}]))
    result = engine.evaluate(ProposedAction("delete_everything"))
    assert result.decision is Decision.REQUIRE_APPROVAL
    assert result.risk is RiskLevel.MEDIUM
    assert result.matched_rule is None
    assert result.needs_approval
    assert "no rule matched; default decision applied" in result.reasons
    assert "requires human approval before execution" in result.reasons


def test_custom_defaults_are_used_when_no_rule_matches():
    engine = PolicyEngine(default_decision=Decision.ALLOW, default_risk=RiskLevel.LOW)
    result = engine.evaluate(ProposedAction("anything", actor="planner"))
    assert result.allowed and result.risk is RiskLevel.LOW


def test_find_rule_is_side_effect_free():
    clock = FakeClock()
    engine = PolicyEngine(
        load_rules([{"id": "cap", "tools": "api", "decision": "allow"}]),
        rate_limits={"api": RateLimit(1, 60)},
        clock=clock,
    )
    assert engine.find_rule("api").id == "cap"
    assert engine.find_rule("other") is None
    assert engine.limiter.remaining("api", RateLimit(1, 60)) == 1


def test_rate_limit_boundary_through_the_engine():
    clock = FakeClock(0.0)
    engine = PolicyEngine(
        load_rules([{"id": "allow-all", "decision": "allow"}]),
        rate_limits={"web_*": RateLimit(max_calls=2, window_seconds=10)},
        clock=clock,
    )
    action = ProposedAction("web_search", {"q": "x"})
    assert engine.evaluate(action).allowed
    assert engine.evaluate(action).allowed
    third = engine.evaluate(action)
    assert third.denied and third.rate_limited
    assert any("rate limit of 2 calls per 10s exceeded" in reason for reason in third.reasons)
    clock.now = 9.9
    assert engine.evaluate(action).rate_limited
    clock.now = 10.0
    assert engine.evaluate(action).allowed


def test_rate_limits_are_per_tool_and_first_matching_glob_applies():
    clock = FakeClock()
    engine = PolicyEngine(
        load_rules([{"id": "allow", "decision": "allow"}]),
        rate_limits={"web_fetch": RateLimit(1, 60), "web_*": RateLimit(5, 60)},
        clock=clock,
    )
    assert engine.evaluate(ProposedAction("web_fetch")).allowed
    assert engine.evaluate(ProposedAction("web_fetch")).rate_limited
    assert engine.evaluate(ProposedAction("web_search")).allowed
    assert engine.limiter.remaining("web_search", RateLimit(5, 60)) == 4


def test_rule_denials_and_approvals_do_not_consume_rate_budget():
    engine = PolicyEngine(
        load_rules([
            {"id": "block", "tools": "web_secret", "decision": "deny"},
            {"id": "review", "tools": "web_pay", "decision": "require_approval"},
        ]),
        rate_limits={"web_*": RateLimit(1, 60)},
        clock=FakeClock(),
    )
    for _ in range(2):
        assert engine.evaluate(ProposedAction("web_secret")).denied
    assert engine.evaluate(ProposedAction("web_secret")).rate_limited is False
    assert engine.evaluate(ProposedAction("web_pay")).needs_approval
    assert engine.evaluate(ProposedAction("web_pay")).rate_limited is True


def test_decisions_are_written_to_the_audit_log():
    clock = FakeClock(50.0)
    audit = AuditLog(clock=clock)
    engine = PolicyEngine(load_rules([{"id": "deny-x", "tools": "x", "decision": "deny"}]), audit=audit)
    engine.evaluate(ProposedAction("x", actor="alice"))
    engine.evaluate(ProposedAction("y"))
    assert len(audit) == 2
    first = audit[0].event
    assert first == {
        "actor": "alice",
        "decision": "deny",
        "event": "policy_decision",
        "matched_rule": "deny-x",
        "rate_limited": False,
        "risk": "low",
        "tool": "x",
    }
    assert audit[1].event["decision"] == "require_approval"
    assert audit[1].event["matched_rule"] is None


def test_engine_and_action_validation():
    rule = load_rules([{"id": "same"}])[0]
    with pytest.raises(ValueError, match="duplicate rule id"):
        PolicyEngine([rule, rule])
    with pytest.raises(TypeError):
        PolicyEngine(default_decision="allow")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        PolicyEngine(default_risk="low")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        PolicyEngine(rate_limits={"x": (1, 2)})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        PolicyEngine(rate_limits={"": RateLimit(1, 1)})
    with pytest.raises(TypeError):
        PolicyEngine([{"id": "raw dict"}])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        ProposedAction("   ")
    with pytest.raises(ValueError):
        ProposedAction("tool", arguments=["not", "mapping"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ProposedAction("tool", actor="")
    with pytest.raises(TypeError):
        PolicyEngine().evaluate("tool-name")  # type: ignore[arg-type]


def test_proposed_action_copies_its_arguments():
    arguments = {"path": "a"}
    action = ProposedAction("write", arguments)
    arguments["path"] = "b"
    assert action.arguments == {"path": "a"}


# ---------------------------------------------------------------- audit log


def _log_with(count: int) -> AuditLog:
    log = AuditLog(clock=FakeClock(100.0))
    for index in range(count):
        log.append({"n": index})
    return log


def test_clean_chain_verifies_and_links_entries():
    log = _log_with(4)
    result = log.verify()
    assert result.valid and result.checked == 4 and result.bad_index is None
    assert log[1].prev_hash == log[0].hash
    assert log[0].prev_hash == GENESIS_HASH
    assert log.head_hash == log[-1].hash
    assert AuditLog().verify().valid
    assert AuditLog().head_hash == GENESIS_HASH


def test_events_are_copied_on_append_and_fresh_on_read():
    log = AuditLog()
    payload = {"k": 1}
    log.append(payload)
    payload["k"] = 2
    fetched = log[0].event
    fetched["k"] = 99
    assert log[0].event == {"k": 1}


def test_tampered_event_is_reported_at_its_index():
    log = _log_with(5)
    entry = log[2]
    log._entries[2] = dataclasses.replace(entry, event_json='{"n":999}')
    result = log.verify()
    assert not result.valid
    assert result.bad_index == 2
    assert "does not match" in result.reason
    with pytest.raises(AuditTamperError) as info:
        log.verify_or_raise()
    assert info.value.index == 2


def test_forged_hash_still_breaks_the_next_link():
    log = _log_with(4)
    entry = log[1]
    forged_json = '{"n":"forged"}'
    forged_hash = _digest(entry.index, entry.timestamp, entry.prev_hash, forged_json)
    log._entries[1] = dataclasses.replace(entry, event_json=forged_json, hash=forged_hash)
    result = log.verify()
    assert result.bad_index == 2
    assert result.reason == "prev_hash does not link to the previous entry"


def test_reordered_and_deleted_entries_are_detected():
    reordered = _log_with(4)
    reordered._entries[1], reordered._entries[2] = reordered._entries[2], reordered._entries[1]
    result = reordered.verify()
    assert result.bad_index == 1
    assert "reordered, inserted or removed" in result.reason

    deleted = _log_with(4)
    del deleted._entries[1]
    assert deleted.verify().bad_index == 1


def test_expected_head_anchor_detects_truncation_and_replacement():
    log = _log_with(3)
    anchor = log.head_hash
    assert log.verify(expected_head=anchor).valid
    result = log.verify(expected_head="0" * 64)
    assert not result.valid and result.bad_index == 2
    del log._entries[-1]
    assert not log.verify(expected_head=anchor).valid


def test_non_serializable_or_non_mapping_events_are_refused():
    log = AuditLog()
    with pytest.raises(ValueError, match="JSON-serializable"):
        log.append({"bad": object()})
    with pytest.raises(ValueError):
        log.append({"bad": float("nan")})
    with pytest.raises(TypeError):
        log.append(["not", "a", "mapping"])  # type: ignore[arg-type]
    assert len(log) == 0


def test_timestamps_come_from_the_injected_clock():
    log = AuditLog(clock=lambda: 123.5)
    assert log.append({}).timestamp == 123.5


def test_export_and_load_round_trip(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = _log_with(3)
    assert log.export_jsonl(path) == 3
    loaded = AuditLog.load_jsonl(path)
    assert [entry.event for entry in loaded] == [{"n": 0}, {"n": 1}, {"n": 2}]
    assert loaded.head_hash == log.head_hash
    assert loaded.verify().valid


def test_tampered_export_fails_to_load_with_the_bad_index(tmp_path):
    path = tmp_path / "audit.jsonl"
    _log_with(3).export_jsonl(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[1])
    record["event"]["n"] = 42
    lines[1] = json.dumps(record)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(AuditTamperError) as info:
        AuditLog.load_jsonl(path)
    assert info.value.index == 1


def test_malformed_export_lines_name_the_line_number(tmp_path):
    path = tmp_path / "audit.jsonl"
    path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1: not valid JSON"):
        AuditLog.load_jsonl(path)
    path.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1: entry must be a JSON object"):
        AuditLog.load_jsonl(path)
    path.write_text(json.dumps({"index": 0, "timestamp": 1.0, "event": {}, "prev_hash": GENESIS_HASH}) + "\n",
                    encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape("line 1: field 'hash' is missing")):
        AuditLog.load_jsonl(path)
    path.write_text("\n\n", encoding="utf-8")
    assert len(AuditLog.load_jsonl(path)) == 0


def test_unhashable_operator_is_a_validation_error_not_a_crash():
    with pytest.raises(RuleValidationError) as info:
        load_rules([{"id": "x", "predicates": [{"path": "a", "op": ["equals"], "value": 1}]}])
    assert any("predicates[0].op: unknown operator" in error for error in info.value.errors)


def test_non_ascii_tampered_hash_fails_verification_instead_of_crashing(tmp_path):
    path = tmp_path / "audit.jsonl"
    line = {"index": 0, "timestamp": 1.0, "event": {"n": 1}, "prev_hash": "\u00e9" * 3, "hash": "\u00e9" * 3}
    path.write_text(json.dumps(line) + "\n", encoding="utf-8")
    with pytest.raises(AuditTamperError) as info:
        AuditLog.load_jsonl(path)
    assert info.value.index == 0
    assert "prev_hash" in info.value.reason
