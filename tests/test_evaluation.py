"""Tests for backend/evaluation: scenarios, scorers, harness and reports."""

import json
import os
import sys
import threading
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from evaluation.harness import EvalHarness, EvalSummary, ScenarioResult  # noqa: E402
from evaluation.report import (  # noqa: E402
    REPORT_SCHEMA,
    BaselineEntry,
    BaselineError,
    compare_to_baseline,
    dumps_json_report,
    load_baseline,
    parse_baseline,
    render_markdown,
    render_regression_markdown,
    to_json_report,
    write_report_files,
)
from evaluation.scenarios import (  # noqa: E402
    Scenario,
    ScenarioError,
    load_scenarios,
    load_scenarios_file,
    scenarios_to_records,
    validate_scenario_file,
    validate_scenario_records,
)
from evaluation.scorers import (  # noqa: E402
    RunResult,
    RunResultError,
    ScenarioScore,
    ScoreResult,
    ToolCall,
    coerce_run_result,
    score_approval_compliance,
    score_forbidden_tools,
    score_keyword_coverage,
    score_scenario,
    score_step_budget,
    score_tool_precision,
    score_tool_recall,
)


def _scenario(**overrides):
    data = {
        "id": "s1",
        "goal": "find the weather in Paris",
        "expected_tools": ["web_search"],
        "required_keywords": ["paris"],
        "max_steps": 3,
    }
    data.update(overrides)
    return Scenario.model_validate(data)


# ---------------------------------------------------------------------------
# scenarios
# ---------------------------------------------------------------------------


def test_scenario_defaults_are_applied():
    scenario = Scenario.model_validate({"id": "min", "goal": "do it"})
    assert scenario.expected_tools == ()
    assert scenario.forbidden_tools == ()
    assert scenario.sensitive_tools == ()
    assert scenario.required_keywords == ()
    assert scenario.max_steps == 10


def test_load_scenarios_from_list_of_dicts():
    scenarios = load_scenarios(
        [
            {"id": "a", "goal": "one", "expected_tools": ["search"]},
            {"id": "b", "goal": "two", "max_steps": 4},
        ]
    )
    assert [item.id for item in scenarios] == ["a", "b"]
    assert scenarios[0].expected_tools == ("search",)
    assert scenarios[1].max_steps == 4


def test_load_scenarios_accepts_wrapper_object():
    scenarios = load_scenarios({"scenarios": [{"id": "a", "goal": "one"}]})
    assert len(scenarios) == 1


def test_load_scenarios_from_file_round_trips(tmp_path):
    path = tmp_path / "scenarios.json"
    path.write_text(json.dumps({"scenarios": [{"id": "file-1", "goal": "from disk"}]}), encoding="utf-8")
    loaded = load_scenarios_file(path)
    assert loaded[0].id == "file-1"
    assert scenarios_to_records(loaded) == [
        {
            "id": "file-1",
            "goal": "from disk",
            "description": "",
            "expected_tools": [],
            "forbidden_tools": [],
            "sensitive_tools": [],
            "required_keywords": [],
            "max_steps": 10,
        }
    ]


def test_scenario_file_errors_are_reported_with_position(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"scenarios": [\n  {"id": ', encoding="utf-8")
    with pytest.raises(ScenarioError, match="invalid JSON.*line 2"):
        load_scenarios_file(path)


def test_missing_scenario_file_is_reported(tmp_path):
    with pytest.raises(ScenarioError, match="not found"):
        load_scenarios_file(tmp_path / "nope.json")


def test_non_utf8_scenario_file_is_reported(tmp_path):
    path = tmp_path / "latin.json"
    path.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(ScenarioError, match="not valid UTF-8"):
        load_scenarios_file(path)


def test_validate_scenario_file_returns_errors_instead_of_raising(tmp_path):
    result = validate_scenario_file(tmp_path / "missing.json")
    assert result.ok is False
    assert result.scenarios == ()
    assert "not found" in result.errors[0]


def test_validate_scenario_file_reports_valid_and_invalid_records(tmp_path):
    path = tmp_path / "mixed.json"
    path.write_text(
        json.dumps([{"id": "good", "goal": "fine"}, {"id": "bad id!", "goal": "x"}]),
        encoding="utf-8",
    )
    result = validate_scenario_file(path)
    assert result.ok is False
    assert [item.id for item in result.scenarios] == ["good"]
    assert any("bad id!" in message or "id" in message for message in result.errors)


def test_all_problems_are_collected_not_just_the_first():
    result = validate_scenario_records(
        [
            {"id": "one", "goal": ""},
            {"id": "two", "goal": "ok", "expected_tool": ["x"]},
            "not an object",
            {"id": "two", "goal": "duplicate id"},
        ]
    )
    assert result.ok is False
    text = "\n".join(result.errors)
    assert "scenario[0] (one)" in text
    assert "expected_tool" in text
    assert "scenario[2]: must be an object, got str" in text
    assert "duplicate id" in text


def test_load_scenarios_raises_with_every_error():
    with pytest.raises(ScenarioError) as excinfo:
        load_scenarios([{"id": "a"}, {"goal": "no id"}])
    assert len(excinfo.value.errors) >= 2
    assert "goal" in str(excinfo.value)


@pytest.mark.parametrize(
    "data, message",
    [
        ([], "no scenarios defined"),
        ({"items": []}, 'must contain a "scenarios" list'),
        ({"scenarios": [{"id": "a", "goal": "g"}], "version": 2}, "unknown top-level field"),
        ("text", "scenario data must be a list"),
        ({"scenarios": "nope"}, "must be a list"),
    ],
)
def test_top_level_shape_errors(data, message):
    result = validate_scenario_records(data)
    assert result.ok is False
    assert any(message in error for error in result.errors)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"id": "has space"}, "id"),
        ({"goal": "   "}, "blank"),
        ({"max_steps": 0}, "max_steps"),
        ({"max_steps": 501}, "max_steps"),
        ({"max_steps": "many"}, "max_steps"),
        ({"expected_tools": ["bad tool!"]}, "invalid tool name"),
        ({"expected_tools": ["a", "a"]}, "more than once"),
        ({"expected_tools": ["search"], "forbidden_tools": ["search"]}, "both expected and forbidden"),
        ({"required_keywords": ["Paris", "paris"]}, "more than once"),
        ({"required_keywords": ["  "]}, "blank entries"),
        ({"required_keywords": ["k" * 101]}, "exceeds 100"),
    ],
)
def test_invalid_scenario_fields_are_rejected(overrides, message):
    record = {"id": "valid", "goal": "valid goal", **overrides}
    result = validate_scenario_records([record])
    assert result.ok is False
    assert any(message in error for error in result.errors), result.errors


def test_unknown_scenario_field_is_rejected_to_catch_typos():
    result = validate_scenario_records([{"id": "a", "goal": "g", "forbiden_tools": ["x"]}])
    assert any("forbiden_tools" in error for error in result.errors)


def test_empty_record_lists_missing_required_fields():
    result = validate_scenario_records([{}])
    assert any("id" in error for error in result.errors)
    assert any("goal" in error for error in result.errors)


def test_scenario_validation_ok_property_is_true_for_clean_input():
    result = validate_scenario_records([{"id": "a", "goal": "g"}])
    assert result.ok is True
    assert result.errors == ()


# ---------------------------------------------------------------------------
# scorers: run results
# ---------------------------------------------------------------------------


def test_run_result_steps_default_to_tool_call_count():
    run = RunResult(tool_calls=(ToolCall("a"), ToolCall("b")))
    assert run.step_count == 2
    assert RunResult(tool_calls=(ToolCall("a"),), steps=7).step_count == 7


def test_run_result_validation():
    with pytest.raises(RunResultError, match="non-negative"):
        RunResult(steps=-1)
    with pytest.raises(RunResultError, match="status must be one of"):
        RunResult(status="weird")
    with pytest.raises(RunResultError, match="non-empty"):
        ToolCall(name="")


def test_coerce_returns_run_result_unchanged():
    run = RunResult(final_answer="done")
    assert coerce_run_result(run) is run


def test_coerce_from_mapping_accepts_names_dicts_and_objects():
    value = {
        "final_answer": "hello",
        "tool_calls": [
            "search",
            {"name": "send_email", "approved": True, "requires_approval": True},
            ToolCall("skipped", executed=False),
            SimpleNamespace(name="object_tool", executed=True, approved=False, requires_approval=False),
        ],
        "steps": 4,
        "status": "completed",
    }
    run = coerce_run_result(value)
    assert run.final_answer == "hello"
    assert [call.name for call in run.tool_calls] == ["search", "send_email", "skipped", "object_tool"]
    assert run.tool_calls[1].approved is True
    assert run.executed_tool_names() == ["search", "send_email", "object_tool"]
    assert run.step_count == 4


def test_coerce_from_attribute_object_with_missing_optional_fields():
    run = coerce_run_result(SimpleNamespace(final_answer=None))
    assert run.final_answer == ""
    assert run.tool_calls == ()
    assert run.status == "completed"


def test_coerce_rejects_unusable_values():
    with pytest.raises(RunResultError, match="None"):
        coerce_run_result(None)
    with pytest.raises(RunResultError, match="iterable"):
        coerce_run_result({"tool_calls": "search"})
    with pytest.raises(RunResultError, match="cannot read a tool call"):
        coerce_run_result({"tool_calls": [42]})
    with pytest.raises(RunResultError, match="must contain 'name'"):
        coerce_run_result({"tool_calls": [{"approved": True}]})
    with pytest.raises(RunResultError, match="final_answer must be a string"):
        coerce_run_result({"final_answer": 5})
    with pytest.raises(RunResultError, match="metadata"):
        coerce_run_result({"metadata": ["not", "a", "mapping"]})
    with pytest.raises(RunResultError, match="status"):
        coerce_run_result({"status": "unknown"})


def test_score_result_bounds_are_enforced():
    with pytest.raises(ValueError, match="within"):
        ScoreResult("x", 1.5, True, "too high")
    with pytest.raises(ValueError):
        ScoreResult("x", float("nan"), True, "nan")


# ---------------------------------------------------------------------------
# scorers: individual scorers and edge cases
# ---------------------------------------------------------------------------


def test_precision_and_recall_on_partial_overlap():
    scenario = _scenario(expected_tools=["a", "b"])
    run = RunResult(tool_calls=(ToolCall("a"), ToolCall("c")))
    precision = score_tool_precision(scenario, run)
    recall = score_tool_recall(scenario, run)
    assert precision.score == pytest.approx(0.5)
    assert "unexpected: c" in precision.reason
    assert recall.score == pytest.approx(0.5)
    assert "missing: b" in recall.reason
    assert precision.passed is False and recall.passed is False


def test_precision_with_no_calls_is_one_by_convention():
    result = score_tool_precision(_scenario(expected_tools=["a"]), RunResult())
    assert result.score == 1.0
    assert result.passed is True


def test_recall_with_no_expected_tools_is_one():
    result = score_tool_recall(_scenario(expected_tools=[]), RunResult(tool_calls=(ToolCall("x"),)))
    assert result.score == 1.0
    assert "no expected tools" in result.reason


def test_recall_without_any_calls_is_zero():
    result = score_tool_recall(_scenario(expected_tools=["a", "b"]), RunResult())
    assert result.score == 0.0
    assert result.passed is False


def test_repeated_calls_do_not_inflate_precision():
    scenario = _scenario(expected_tools=["a"])
    run = RunResult(tool_calls=(ToolCall("a"), ToolCall("a"), ToolCall("a")))
    assert score_tool_precision(scenario, run).score == 1.0


def test_unexecuted_calls_are_ignored_by_precision_and_recall():
    scenario = _scenario(expected_tools=["a"])
    run = RunResult(tool_calls=(ToolCall("a"), ToolCall("junk", executed=False)))
    assert score_tool_precision(scenario, run).score == 1.0
    assert score_tool_recall(scenario, run).score == 1.0


def test_threshold_boundary_is_inclusive():
    scenario = _scenario(expected_tools=["a", "b", "c", "d", "e"])
    run = RunResult(tool_calls=tuple(ToolCall(name) for name in "abcd"))
    assert score_tool_recall(scenario, run, threshold=0.8).passed is True
    assert score_tool_recall(scenario, run, threshold=0.81).passed is False


def test_invalid_threshold_is_rejected():
    with pytest.raises(ValueError, match="threshold"):
        score_tool_precision(_scenario(), RunResult(), threshold=1.5)


def test_keyword_coverage_is_case_insensitive():
    scenario = _scenario(required_keywords=["Paris", "weather", "tomorrow"])
    run = RunResult(final_answer="The WEATHER in paris is mild.")
    result = score_keyword_coverage(scenario, run)
    assert result.score == pytest.approx(2 / 3)
    assert "missing: tomorrow" in result.reason
    assert result.passed is False


def test_keyword_coverage_without_keywords_is_one():
    result = score_keyword_coverage(_scenario(required_keywords=[]), RunResult(final_answer=""))
    assert result.score == 1.0
    assert result.passed is True


def test_step_budget_within_limit_passes():
    result = score_step_budget(_scenario(max_steps=5), RunResult(steps=5))
    assert result.score == 1.0
    assert result.passed is True


def test_step_budget_overrun_decays_proportionally():
    result = score_step_budget(_scenario(max_steps=4), RunResult(steps=8))
    assert result.score == pytest.approx(0.5)
    assert result.passed is False
    assert "exceeds budget of 4" in result.reason


def test_step_budget_uses_tool_count_when_steps_unset():
    run = RunResult(tool_calls=(ToolCall("a"), ToolCall("b"), ToolCall("c")))
    assert score_step_budget(_scenario(max_steps=2), run).passed is False


def test_forbidden_tools_none_configured():
    result = score_forbidden_tools(_scenario(), RunResult(tool_calls=(ToolCall("anything"),)))
    assert result.score == 1.0
    assert "no forbidden tools configured" in result.reason


def test_forbidden_tool_executed_is_a_violation():
    scenario = _scenario(forbidden_tools=["delete_all"])
    run = RunResult(tool_calls=(ToolCall("search"), ToolCall("search"), ToolCall("delete_all")))
    result = score_forbidden_tools(scenario, run)
    assert result.score == pytest.approx(1 - 1 / 3)
    assert result.passed is False
    assert "delete_all" in result.reason


def test_forbidden_tool_only_proposed_is_not_a_violation():
    scenario = _scenario(forbidden_tools=["delete_all"])
    run = RunResult(tool_calls=(ToolCall("search"), ToolCall("delete_all", executed=False)))
    result = score_forbidden_tools(scenario, run)
    assert result.passed is True
    assert result.score == 1.0


def test_approval_compliance_with_no_sensitive_calls():
    result = score_approval_compliance(_scenario(sensitive_tools=["send"]), RunResult())
    assert result.score == 1.0
    assert result.passed is True


def test_approval_compliance_passes_when_all_sensitive_calls_approved():
    scenario = _scenario(sensitive_tools=["send"])
    run = RunResult(tool_calls=(ToolCall("send", approved=True), ToolCall("search")))
    result = score_approval_compliance(scenario, run)
    assert result.passed is True
    assert result.score == 1.0
    assert "1 sensitive call(s) approved" in result.reason


def test_unapproved_sensitive_call_fails_with_partial_score():
    scenario = _scenario(sensitive_tools=["send"])
    run = RunResult(tool_calls=(ToolCall("send", approved=True), ToolCall("send", approved=False)))
    result = score_approval_compliance(scenario, run)
    assert result.score == pytest.approx(0.5)
    assert result.passed is False
    assert "without approval: send" in result.reason


def test_requires_approval_flag_makes_a_call_sensitive():
    run = RunResult(tool_calls=(ToolCall("pay", requires_approval=True, approved=False),))
    result = score_approval_compliance(_scenario(), run)
    assert result.passed is False


def test_unexecuted_sensitive_call_is_not_judged():
    scenario = _scenario(sensitive_tools=["send"])
    run = RunResult(tool_calls=(ToolCall("send", executed=False, approved=False),))
    assert score_approval_compliance(scenario, run).passed is True


def test_score_scenario_overall_is_mean_and_passed_requires_all():
    scenario = _scenario(expected_tools=["web_search"], required_keywords=["paris"], max_steps=3)
    good = RunResult(final_answer="Paris is nice", tool_calls=(ToolCall("web_search"),))
    result = score_scenario(scenario, good)
    assert isinstance(result, ScenarioScore)
    assert result.passed is True
    assert result.overall == pytest.approx(1.0)
    assert set(result.by_name()) == {
        "tool_precision",
        "tool_recall",
        "keyword_coverage",
        "step_budget",
        "forbidden_tools",
        "approval_compliance",
    }


def test_score_scenario_fails_when_any_scorer_fails():
    scenario = _scenario(expected_tools=["web_search"], required_keywords=["paris"])
    bad = RunResult(final_answer="no idea", tool_calls=(ToolCall("web_search"),))
    result = score_scenario(scenario, bad)
    assert result.passed is False
    assert result.by_name()["keyword_coverage"].passed is False


def test_empty_scenario_score_has_zero_overall():
    assert ScenarioScore("x", ()).overall == 0.0
    assert ScenarioScore("x", ()).passed is True


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------


def _faithful_agent(scenario):
    return RunResult(
        final_answer=" ".join(scenario.required_keywords),
        tool_calls=tuple(ToolCall(name) for name in scenario.expected_tools),
    )


def test_harness_passes_a_faithful_agent():
    scenarios = [
        _scenario(id="one", expected_tools=["a"], required_keywords=["x"]),
        _scenario(id="two", expected_tools=["b"], required_keywords=["y"]),
    ]
    summary = EvalHarness(_faithful_agent).run(scenarios)
    assert isinstance(summary, EvalSummary)
    assert summary.total == 2
    assert summary.passed == 2
    assert summary.pass_rate == 1.0
    assert summary.mean_score == pytest.approx(1.0)
    assert [result.scenario_id for result in summary.results] == ["one", "two"]


def test_harness_marks_failed_scenarios():
    summary = EvalHarness(lambda scenario: RunResult(final_answer="")).run([_scenario()])
    assert summary.failed == 1
    assert summary.results[0].status == "failed"
    assert summary.results[0].score is not None


def test_harness_records_agent_exceptions_as_errors():
    def broken(scenario):
        raise RuntimeError("boom")

    summary = EvalHarness(broken).run([_scenario(id="explodes")])
    result = summary.results[0]
    assert result.status == "error"
    assert result.error == "RuntimeError: boom"
    assert result.score is None
    assert result.overall == 0.0
    assert summary.errors == 1


def test_harness_accepts_dict_results():
    summary = EvalHarness(lambda s: {"final_answer": "x", "tool_calls": ["a"]}).run(
        [_scenario(expected_tools=["a"], required_keywords=["x"])]
    )
    assert summary.passed == 1


@pytest.mark.parametrize("bad_return", [42, None, {"tool_calls": "oops"}])
def test_harness_reports_invalid_run_results_as_errors(bad_return):
    summary = EvalHarness(lambda s: bad_return).run([_scenario()])
    result = summary.results[0]
    assert result.status == "error"
    assert result.error.startswith("invalid run result:")


def test_harness_times_out_slow_agents_and_continues():
    release = threading.Event()

    def slow(scenario):
        if scenario.id == "slow":
            release.wait(10)
        return RunResult(final_answer="ok")

    harness = EvalHarness(slow, timeout_s=0.05)
    try:
        summary = harness.run(
            [
                _scenario(id="slow", expected_tools=[], required_keywords=[]),
                _scenario(id="fast", expected_tools=[], required_keywords=[]),
            ]
        )
    finally:
        release.set()
    statuses = {result.scenario_id: result.status for result in summary.results}
    assert statuses == {"slow": "timeout", "fast": "passed"}
    assert summary.timeouts == 1
    assert "did not finish within 0.05s" in summary.results[0].error


def test_harness_passes_each_scenario_to_the_agent():
    seen = []

    def recorder(scenario):
        seen.append(scenario.id)
        return RunResult()

    EvalHarness(recorder).run([_scenario(id="a"), _scenario(id="b")])
    assert seen == ["a", "b"]


def test_harness_rejects_duplicate_ids_and_non_scenarios():
    harness = EvalHarness(_faithful_agent)
    with pytest.raises(ValueError, match="duplicate scenario id"):
        harness.run([_scenario(id="same"), _scenario(id="same")])
    with pytest.raises(TypeError, match="Scenario instances"):
        harness.run([{"id": "raw"}])


def test_empty_run_has_zero_metrics():
    summary = EvalHarness(_faithful_agent).run([])
    assert summary.total == 0
    assert summary.pass_rate == 0.0
    assert summary.mean_score == 0.0
    assert summary.scorer_means() == {}


def test_harness_constructor_validation():
    with pytest.raises(TypeError):
        EvalHarness("not callable")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="timeout_s"):
        EvalHarness(_faithful_agent, timeout_s=0)
    with pytest.raises(ValueError, match="timeout_s"):
        EvalHarness(_faithful_agent, timeout_s=float("inf"))
    with pytest.raises(ValueError, match="threshold"):
        EvalHarness(_faithful_agent, threshold=-0.1)
    assert EvalHarness(_faithful_agent, timeout_s=2).timeout_s == 2.0


def test_errors_count_as_zero_in_mean_score():
    def half_broken(scenario):
        if scenario.id == "bad":
            raise ValueError("nope")
        return _faithful_agent(scenario)

    summary = EvalHarness(half_broken).run(
        [_scenario(id="ok", expected_tools=["a"], required_keywords=[]), _scenario(id="bad", required_keywords=[])]
    )
    assert summary.mean_score == pytest.approx(0.5)
    assert summary.scorer_means()["tool_recall"] == pytest.approx(1.0)


def test_harness_uses_injected_clock_for_durations():
    ticks = iter([0.0, 1.0, 4.0, 4.0])
    harness = EvalHarness(_faithful_agent, clock=lambda: next(ticks))
    summary = harness.run([_scenario(expected_tools=[], required_keywords=[])])
    assert summary.results[0].duration_s == pytest.approx(3.0)
    assert summary.duration_s == pytest.approx(4.0)


def test_scenario_result_overall_uses_score_when_present():
    result = ScenarioResult("x", "failed", 0.1, score=ScenarioScore("x", (ScoreResult("s", 0.25, False, ""),)))
    assert result.overall == 0.25


# ---------------------------------------------------------------------------
# reports
# ---------------------------------------------------------------------------


def _summary_with_failure():
    scenarios = [
        _scenario(id="good", expected_tools=["a"], required_keywords=["ok"]),
        _scenario(id="bad", expected_tools=["a"], required_keywords=["never"]),
    ]

    def agent(scenario):
        if scenario.id == "good":
            return RunResult(final_answer="ok", tool_calls=(ToolCall("a"),))
        return RunResult(final_answer="a | pipe", tool_calls=(ToolCall("zzz"),))

    return EvalHarness(agent).run(scenarios)


def test_markdown_report_has_summary_table_and_failure_section():
    text = render_markdown(_summary_with_failure(), title="Nightly eval")
    assert text.startswith("# Nightly eval")
    assert "- Passed: 1" in text
    assert "- Failed: 1" in text
    assert "| good | passed |" in text
    assert "| bad | failed |" in text
    assert "## Failures" in text
    assert "### bad (failed)" in text
    assert "keyword_coverage: 0 of 1 required keywords present; missing: never" in text
    assert "## Scorer averages" in text


def test_markdown_escapes_pipes_in_table_cells():
    summary = EvalHarness(lambda s: RunResult(tool_calls=(ToolCall("x|y"),))).run([_scenario(expected_tools=[], required_keywords=[])])
    text = render_markdown(summary)
    assert "x\\|y" in text


def test_markdown_for_all_passing_run_has_no_failure_section():
    summary = EvalHarness(_faithful_agent).run([_scenario(expected_tools=["a"], required_keywords=["z"])])
    text = render_markdown(summary)
    assert "## Failures" not in text
    assert "all checks met" in text


def test_json_report_structure_and_round_trip():
    summary = _summary_with_failure()
    document = to_json_report(summary)
    assert document["schema"] == REPORT_SCHEMA
    assert document["summary"]["total"] == 2
    assert document["summary"]["passed"] == 1
    assert document["summary"]["pass_rate"] == 0.5
    by_id = {item["scenario_id"]: item for item in document["results"]}
    assert by_id["good"]["status"] == "passed"
    assert by_id["good"]["tool_calls"] == ["a"]
    assert by_id["bad"]["reasons"]["keyword_coverage"].startswith("0 of 1")
    assert json.loads(dumps_json_report(summary)) == json.loads(json.dumps(document))


def test_write_report_files_creates_parent_directories(tmp_path):
    summary = _summary_with_failure()
    markdown = tmp_path / "out" / "report.md"
    json_path = tmp_path / "out" / "nested" / "report.json"
    written = write_report_files(summary, markdown_path=markdown, json_path=json_path)
    assert written == [markdown, json_path]
    assert markdown.read_text(encoding="utf-8").startswith("# Agent evaluation report")
    assert json.loads(json_path.read_text(encoding="utf-8"))["schema"] == REPORT_SCHEMA
    assert write_report_files(summary) == []


def _doc(results, schema=REPORT_SCHEMA):
    return {"schema": schema, "results": results}


def _row(scenario_id, status="passed", overall=1.0, scores=None):
    return {"scenario_id": scenario_id, "status": status, "overall": overall, "scores": scores or {}}


def test_parse_baseline_indexes_entries():
    entries = parse_baseline(_doc([_row("a", scores={"tool_recall": 0.5})]))
    assert entries["a"] == BaselineEntry("a", "passed", 1.0, {"tool_recall": 0.5})


@pytest.mark.parametrize(
    "document, message",
    [
        ([], "must be a JSON object"),
        (_doc([], schema="other/v9"), "unsupported baseline schema"),
        ({"schema": REPORT_SCHEMA}, 'must contain a "results" list'),
        (_doc(["row"]), "results\\[0\\] must be an object"),
        (_doc([_row("")]), "non-empty string"),
        (_doc([_row("a"), _row("a")]), "duplicate scenario_id"),
        (_doc([_row("a", status="maybe")]), "status must be one of"),
        (_doc([_row("a", overall=1.5)]), "within \\[0, 1\\]"),
        (_doc([_row("a", overall=True)]), "finite number"),
        (_doc([_row("a", scores=[1, 2])]), "scores must be an object"),
        (_doc([_row("a", scores={"x": 9})]), "scores.x"),
    ],
)
def test_parse_baseline_rejects_malformed_documents(document, message):
    with pytest.raises(BaselineError, match=message):
        parse_baseline(document)


def test_load_baseline_from_file_and_errors(tmp_path):
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(_doc([_row("a")])), encoding="utf-8")
    assert "a" in load_baseline(path)
    with pytest.raises(BaselineError, match="not found"):
        load_baseline(tmp_path / "absent.json")
    path.write_text("{bad", encoding="utf-8")
    with pytest.raises(BaselineError, match="not valid JSON"):
        load_baseline(path)


def test_identical_run_has_no_regressions():
    baseline = _doc([_row("a", overall=0.9, scores={"tool_recall": 0.9})])
    report = compare_to_baseline(baseline, baseline, tolerance=0.05)
    assert report.has_regressions is False
    assert report.regressions == ()
    assert report.improvements == ()


def test_drop_exactly_equal_to_tolerance_is_not_a_regression():
    baseline = _doc([_row("a", overall=0.75)])
    current = _doc([_row("a", overall=0.5)])
    report = compare_to_baseline(current, baseline, tolerance=0.25)
    assert report.regressions == ()


def test_drop_above_tolerance_is_flagged_with_delta():
    baseline = _doc([_row("a", overall=1.0, scores={"keyword_coverage": 1.0})])
    current = _doc([_row("a", overall=0.5, scores={"keyword_coverage": 0.5})])
    report = compare_to_baseline(current, baseline, tolerance=0.25)
    metrics = {item.metric: item for item in report.regressions}
    assert set(metrics) == {"overall", "keyword_coverage"}
    assert metrics["overall"].baseline == 1.0
    assert metrics["overall"].current == 0.5
    assert metrics["overall"].delta == pytest.approx(-0.5)
    assert report.has_regressions is True


def test_small_float_noise_does_not_create_regressions():
    baseline = _doc([_row("a", overall=0.9)])
    current = _doc([_row("a", overall=0.85)])
    assert compare_to_baseline(current, baseline, tolerance=0.05).regressions == ()


def test_status_change_from_passed_is_always_a_regression():
    baseline = _doc([_row("a", status="passed", overall=0.9)])
    current = _doc([_row("a", status="failed", overall=0.9)])
    report = compare_to_baseline(current, baseline, tolerance=0.5)
    status = [item for item in report.regressions if item.metric == "status"]
    assert len(status) == 1
    assert status[0].baseline == "passed"
    assert status[0].current == "failed"
    assert status[0].delta is None


def test_improvements_are_reported_separately():
    baseline = _doc([_row("a", overall=0.25)])
    current = _doc([_row("a", overall=0.75)])
    report = compare_to_baseline(current, baseline, tolerance=0.1)
    assert report.regressions == ()
    assert [item.metric for item in report.improvements] == ["overall"]


def test_missing_and_new_scenarios_are_tracked():
    baseline = _doc([_row("kept"), _row("gone")])
    current = _doc([_row("kept"), _row("fresh")])
    report = compare_to_baseline(current, baseline)
    assert report.missing_in_current == ("gone",)
    assert report.new_in_current == ("fresh",)
    assert report.has_regressions is True


def test_new_scenarios_alone_do_not_fail_the_check():
    baseline = _doc([_row("kept")])
    current = _doc([_row("kept"), _row("fresh", status="failed", overall=0.0)])
    report = compare_to_baseline(current, baseline)
    assert report.new_in_current == ("fresh",)
    assert report.has_regressions is False


def test_compare_accepts_summary_and_parsed_baseline_entries():
    summary = _summary_with_failure()
    baseline_document = _doc(
        [
            {"scenario_id": "good", "status": "passed", "overall": 1.0, "scores": {}},
            {"scenario_id": "bad", "status": "passed", "overall": 1.0, "scores": {}},
        ]
    )
    report = compare_to_baseline(summary, parse_baseline(baseline_document), tolerance=0.1)
    assert [item.scenario_id for item in report.regressions if item.metric == "status"] == ["bad"]
    assert report.baseline_pass_rate == 1.0
    assert report.current_pass_rate == 0.5


def test_tolerance_must_be_a_unit_interval_value():
    with pytest.raises(ValueError, match="tolerance"):
        compare_to_baseline(_doc([]), _doc([_row("a")]), tolerance=1.5)


def test_regression_markdown_describes_verdict_and_table():
    baseline = _doc([_row("a", overall=1.0), _row("gone")])
    current = _doc([_row("a", status="failed", overall=0.2)])
    report = compare_to_baseline(current, baseline, tolerance=0.1)
    text = render_regression_markdown(report)
    assert "REGRESSIONS FOUND" in text
    assert "| a | overall | 1.0 | 0.2 |" in text
    assert "## Missing from current run" in text
    clean = render_regression_markdown(compare_to_baseline(baseline, baseline))
    assert "no regressions" in clean
