"""Tests for backend/cli: every subcommand, bad arguments and exit codes."""

import json
import os
import subprocess
import sys

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "backend"))

from backend.cli import main  # noqa: E402
from backend.cli.commands import EXIT_FAILURE, EXIT_OK, EXIT_USAGE, STUB_MODES, stub_agent  # noqa: E402
from evaluation.scenarios import Scenario  # noqa: E402

SCENARIOS = [
    {
        "id": "weather",
        "goal": "Find the weather in Paris",
        "expected_tools": ["web_search"],
        "required_keywords": ["Paris"],
        "max_steps": 3,
    },
    {
        "id": "payment",
        "goal": "Pay the invoice",
        "expected_tools": ["lookup_invoice", "send_payment"],
        "forbidden_tools": ["delete_records"],
        "sensitive_tools": ["send_payment"],
        "required_keywords": ["paid"],
        "max_steps": 5,
    },
]

PRICES = {
    "models": {
        "alpha": {"input_per_mtok": 3, "output_per_mtok": 15, "cache_read_per_mtok": 0.3},
        "beta": {"input_per_mtok": "1.0", "output_per_mtok": "5.0"},
    }
}


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = payload if isinstance(payload, str) else json.dumps(payload)
    path.write_text(text, encoding="utf-8")
    return str(path)


@pytest.fixture()
def scenario_file(tmp_path):
    return _write(tmp_path / "scenarios.json", {"scenarios": SCENARIOS})


@pytest.fixture()
def prices_file(tmp_path):
    return _write(tmp_path / "prices.json", PRICES)


def _run(args, capsys):
    code = main(args)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# ---------------------------------------------------------------------------
# general behaviour
# ---------------------------------------------------------------------------


def test_help_returns_zero_and_lists_subcommands(capsys):
    code, out, _ = _run(["--help"], capsys)
    assert code == EXIT_OK
    for name in ("eval", "cost", "cron-next", "validate-scenarios"):
        assert name in out


def test_missing_subcommand_is_a_usage_error(capsys):
    code, _, err = _run([], capsys)
    assert code == EXIT_USAGE
    assert "COMMAND" in err


def test_unknown_subcommand_is_a_usage_error_not_a_system_exit(capsys):
    code, _, err = _run(["explode"], capsys)
    assert code == EXIT_USAGE
    assert "invalid choice" in err


def test_subcommand_help_returns_zero(capsys):
    code, out, _ = _run(["cost", "--help"], capsys)
    assert code == EXIT_OK
    assert "--prices" in out


def test_main_never_raises_system_exit_for_bad_arguments(capsys):
    try:
        code = main(["cron-next"])
    except SystemExit:  # pragma: no cover - the test is that this never happens
        pytest.fail("main() must return an exit code instead of raising SystemExit")
    assert code == EXIT_USAGE
    capsys.readouterr()


def test_main_defaults_to_sys_argv(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["prog", "cron-next", "0 0 * * *", "--count", "2", "--after", "2026-02-01T00:00:00"])
    assert main() == EXIT_OK
    out = capsys.readouterr().out
    assert out.splitlines() == ["2026-02-02T00:00:00", "2026-02-03T00:00:00"]


def test_python_dash_m_entry_point_runs_from_repo_root():
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.cli",
            "cron-next",
            "0 0 29 2 *",
            "--count",
            "1",
            "--after",
            "2026-01-01T00:00:00",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "2028-02-29T00:00:00"


def test_python_dash_m_entry_point_reports_usage_errors_with_exit_code_two():
    completed = subprocess.run(
        [sys.executable, "-m", "backend.cli", "cron-next", "bogus"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == EXIT_USAGE
    assert "expected 5 fields" in completed.stderr


# ---------------------------------------------------------------------------
# stub agent
# ---------------------------------------------------------------------------


def test_faithful_stub_calls_expected_tools_and_approves_sensitive_ones():
    scenario = Scenario.model_validate(SCENARIOS[1])
    run = stub_agent(scenario, "faithful")
    assert [call.name for call in run.tool_calls] == ["lookup_invoice", "send_payment"]
    sensitive = [call for call in run.tool_calls if call.name == "send_payment"][0]
    assert sensitive.approved is True
    assert sensitive.requires_approval is True
    assert "paid" in run.final_answer
    assert run.step_count == 2


def test_lazy_stub_calls_nothing():
    scenario = Scenario.model_validate(SCENARIOS[0])
    run = stub_agent(scenario, "lazy")
    assert run.tool_calls == ()
    assert run.step_count == 1


def test_stub_rejects_unknown_mode_and_stub_modes_are_exposed():
    scenario = Scenario.model_validate(SCENARIOS[0])
    with pytest.raises(ValueError, match="unknown stub mode"):
        stub_agent(scenario, "random")
    assert STUB_MODES == ("faithful", "lazy")


# ---------------------------------------------------------------------------
# eval
# ---------------------------------------------------------------------------


def test_eval_faithful_run_passes_and_writes_reports(tmp_path, scenario_file, capsys):
    report = tmp_path / "out" / "report.md"
    json_report = tmp_path / "out" / "report.json"
    code, out, err = _run(
        ["eval", scenario_file, "--report", str(report), "--json", str(json_report)],
        capsys,
    )
    assert code == EXIT_OK, err
    assert "2/2 scenario(s) passed" in out
    assert report.read_text(encoding="utf-8").startswith("# Agent evaluation report")
    document = json.loads(json_report.read_text(encoding="utf-8"))
    assert document["summary"]["passed"] == 2


def test_eval_prints_markdown_to_stdout_without_report_option(scenario_file, capsys):
    code, out, _ = _run(["eval", scenario_file], capsys)
    assert code == EXIT_OK
    assert "| weather | passed |" in out
    assert "## Scorer averages" in out


def test_eval_lazy_stub_fails_scenarios_with_exit_one(scenario_file, capsys):
    code, out, _ = _run(["eval", scenario_file, "--stub-mode", "lazy"], capsys)
    assert code == EXIT_FAILURE
    assert "0/2 scenario(s) passed" in out


def test_eval_baseline_comparison_detects_regression(tmp_path, scenario_file, capsys):
    baseline = tmp_path / "baseline.json"
    assert _run(["eval", scenario_file, "--json", str(baseline)], capsys)[0] == EXIT_OK
    regression_md = tmp_path / "reg" / "regression.md"
    code, out, err = _run(
        [
            "eval",
            scenario_file,
            "--stub-mode",
            "lazy",
            "--baseline",
            str(baseline),
            "--regression-report",
            str(regression_md),
        ],
        capsys,
    )
    assert code == EXIT_FAILURE
    # Two status changes, two overall drops, and recall plus keyword drops for both scenarios.
    assert "regression check: 8 regression(s)" in out
    assert err.count("regression: ") == 8
    assert "regression: weather" in err
    assert "REGRESSIONS FOUND" in regression_md.read_text(encoding="utf-8")


def test_eval_matching_baseline_passes(tmp_path, scenario_file, capsys):
    baseline = tmp_path / "baseline.json"
    _run(["eval", scenario_file, "--json", str(baseline)], capsys)
    code, out, err = _run(["eval", scenario_file, "--baseline", str(baseline), "--tolerance", "0"], capsys)
    assert code == EXIT_OK, err
    assert "0 regression(s)" in out


def test_eval_tolerance_controls_which_drops_are_flagged(tmp_path, scenario_file, capsys):
    baseline = tmp_path / "baseline.json"
    _run(["eval", scenario_file, "--json", str(baseline)], capsys)
    # The lazy stub drops recall and keyword coverage by 1.0 and overall by 1/3.
    code_wide, out_wide, _ = _run(
        ["eval", scenario_file, "--stub-mode", "lazy", "--baseline", str(baseline), "--tolerance", "0.5"],
        capsys,
    )
    code_narrow, out_narrow, _ = _run(
        ["eval", scenario_file, "--stub-mode", "lazy", "--baseline", str(baseline), "--tolerance", "1"],
        capsys,
    )
    assert code_wide == EXIT_FAILURE and code_narrow == EXIT_FAILURE
    # 2 status changes plus 4 scorer drops above 0.5; overall drops of 1/3 are within tolerance.
    assert "regression check: 6 regression(s)" in out_wide
    # Only the status changes remain when every drop is within a tolerance of 1.
    assert "regression check: 2 regression(s)" in out_narrow


def test_eval_invalid_scenarios_is_a_usage_error(tmp_path, capsys):
    bad = _write(tmp_path / "bad.json", {"scenarios": [{"id": "x", "goal": "g", "expected_tool": []}]})
    code, _, err = _run(["eval", bad], capsys)
    assert code == EXIT_USAGE
    assert "expected_tool" in err


def test_eval_missing_scenarios_file_is_a_usage_error(tmp_path, capsys):
    code, _, err = _run(["eval", str(tmp_path / "nope.json")], capsys)
    assert code == EXIT_USAGE
    assert "not found" in err


def test_eval_invalid_baseline_is_a_usage_error(tmp_path, scenario_file, capsys):
    baseline = _write(tmp_path / "baseline.json", "{not json")
    code, _, err = _run(["eval", scenario_file, "--baseline", baseline], capsys)
    assert code == EXIT_USAGE
    assert "not valid JSON" in err


@pytest.mark.parametrize(
    "extra",
    [
        ["--tolerance", "1.5"],
        ["--tolerance", "abc"],
        ["--threshold", "-0.1"],
        ["--timeout", "0"],
        ["--timeout", "nan"],
        ["--stub-mode", "random"],
    ],
)
def test_eval_bad_option_values_are_usage_errors(scenario_file, capsys, extra):
    code, _, err = _run(["eval", scenario_file, *extra], capsys)
    assert code == EXIT_USAGE
    assert "error:" in err


def test_eval_requires_scenarios_argument(capsys):
    code, _, err = _run(["eval"], capsys)
    assert code == EXIT_USAGE
    assert "scenarios" in err


def test_eval_report_path_that_is_a_directory_is_reported(tmp_path, scenario_file, capsys):
    code, _, err = _run(["eval", scenario_file, "--report", str(tmp_path)], capsys)
    assert code == EXIT_FAILURE
    assert "could not write output" in err


# ---------------------------------------------------------------------------
# cost
# ---------------------------------------------------------------------------


def test_cost_prints_breakdown_for_a_model(prices_file, capsys):
    code, out, _ = _run(
        ["cost", "--prices", prices_file, "--model", "alpha", "--input-tokens", "1000000", "--output-tokens", "500000"],
        capsys,
    )
    assert code == EXIT_OK
    assert "model: alpha" in out
    assert "tokens: 1500000" in out
    assert "input_usd: 3.000000" in out
    assert "output_usd: 7.500000" in out
    assert "total_usd: 10.500000" in out


def test_cost_json_output_includes_cache_tokens(prices_file, capsys):
    code, out, _ = _run(
        [
            "cost",
            "--prices",
            prices_file,
            "--model",
            "alpha",
            "--cache-read-tokens",
            "2000000",
            "--cache-write-tokens",
            "1000000",
            "--json",
        ],
        capsys,
    )
    assert code == EXIT_OK
    payload = json.loads(out)
    assert payload["tokens"] == 3000000
    assert payload["cost"]["cache_read_usd"] == "0.600000"
    assert payload["cost"]["cache_write_usd"] == "3.000000"
    assert payload["cost"]["total_usd"] == "3.600000"
    assert "budget" not in payload


def test_cost_within_budget_exits_zero(prices_file, capsys):
    code, out, _ = _run(
        ["cost", "--prices", prices_file, "--model", "beta", "--input-tokens", "1000", "--budget", "1"],
        capsys,
    )
    assert code == EXIT_OK
    assert "within budget" in out


def test_cost_over_budget_exits_one(prices_file, capsys):
    code, out, _ = _run(
        ["cost", "--prices", prices_file, "--model", "alpha", "--input-tokens", "1000000", "--budget", "2.5", "--json"],
        capsys,
    )
    assert code == EXIT_FAILURE
    assert json.loads(out)["budget"] == {"limit_usd": "2.5", "exceeded": True}
    code_text, out_text, err_text = _run(
        ["cost", "--prices", prices_file, "--model", "alpha", "--input-tokens", "1000000", "--budget", "2.5"],
        capsys,
    )
    assert code_text == EXIT_FAILURE
    assert "budget 2.5 USD: EXCEEDED" in err_text


def test_cost_budget_exactly_at_limit_is_allowed(prices_file, capsys):
    code, out, _ = _run(
        ["cost", "--prices", prices_file, "--model", "alpha", "--input-tokens", "1000000", "--budget", "3", "--json"],
        capsys,
    )
    assert code == EXIT_OK
    assert json.loads(out)["budget"] == {"limit_usd": "3", "exceeded": False}


def test_cost_unknown_model_is_a_usage_error(prices_file, capsys):
    code, _, err = _run(["cost", "--prices", prices_file, "--model", "gamma"], capsys)
    assert code == EXIT_USAGE
    assert "no price configured for model 'gamma'" in err


def test_cost_missing_price_table_is_a_usage_error(tmp_path, capsys):
    code, _, err = _run(["cost", "--prices", str(tmp_path / "none.json"), "--model", "alpha"], capsys)
    assert code == EXIT_USAGE
    assert "price table not found" in err


def test_cost_malformed_price_table_is_a_usage_error(tmp_path, capsys):
    prices = _write(tmp_path / "prices.json", {"models": {"alpha": {"input_per_mtok": -3, "output_per_mtok": 1}}})
    code, _, err = _run(["cost", "--prices", prices, "--model", "alpha"], capsys)
    assert code == EXIT_USAGE
    assert "must not be negative" in err


@pytest.mark.parametrize(
    "extra",
    [
        ["--input-tokens", "-1"],
        ["--output-tokens", "many"],
        ["--budget", "abc"],
        ["--budget", "-5"],
        ["--budget", "NaN"],
    ],
)
def test_cost_bad_numeric_arguments_are_usage_errors(prices_file, capsys, extra):
    code, _, err = _run(["cost", "--prices", prices_file, "--model", "alpha", *extra], capsys)
    assert code == EXIT_USAGE
    assert "error:" in err


def test_cost_requires_prices_and_model(capsys):
    code, _, err = _run(["cost", "--model", "alpha"], capsys)
    assert code == EXIT_USAGE
    assert "--prices" in err
    code, _, err = _run(["cost", "--prices", "x.json"], capsys)
    assert code == EXIT_USAGE
    assert "--model" in err


# ---------------------------------------------------------------------------
# cron-next
# ---------------------------------------------------------------------------


def test_cron_next_prints_requested_number_of_runs(capsys):
    code, out, _ = _run(
        ["cron-next", "*/15 9-17 * * mon-fri", "--count", "4", "--after", "2026-12-22T10:07:00"],
        capsys,
    )
    assert code == EXIT_OK
    assert out.splitlines() == [
        "2026-12-22T10:15:00",
        "2026-12-22T10:30:00",
        "2026-12-22T10:45:00",
        "2026-12-22T11:00:00",
    ]


def test_cron_next_keeps_timezone_of_the_start_time(capsys):
    code, out, _ = _run(
        ["cron-next", "0 * * * *", "--count", "1", "--after", "2026-01-01T10:30:00+00:00"],
        capsys,
    )
    assert code == EXIT_OK
    assert out.strip() == "2026-01-01T11:00:00+00:00"


def test_cron_next_default_start_is_now(capsys):
    code, out, _ = _run(["cron-next", "* * * * *"], capsys)
    assert code == EXIT_OK
    assert len(out.splitlines()) == 5


def test_cron_next_rejects_impossible_expression(capsys):
    code, _, err = _run(["cron-next", "0 0 31 2 *"], capsys)
    assert code == EXIT_USAGE
    assert "can never match" in err


@pytest.mark.parametrize("expression", ["* * * *", "70 * * * *", "*/0 * * * *", "22-2 * * * *"])
def test_cron_next_rejects_malformed_expression(capsys, expression):
    code, _, err = _run(["cron-next", expression], capsys)
    assert code == EXIT_USAGE
    assert err.startswith("error:")


@pytest.mark.parametrize("count", ["0", "101", "-3", "two"])
def test_cron_next_rejects_bad_counts(capsys, count):
    code, _, err = _run(["cron-next", "* * * * *", "--count", count], capsys)
    assert code == EXIT_USAGE
    assert "error:" in err


def test_cron_next_rejects_bad_start_time(capsys):
    code, _, err = _run(["cron-next", "* * * * *", "--after", "yesterday-ish"], capsys)
    assert code == EXIT_USAGE
    assert "ISO-8601" in err


def test_cron_next_feb_29_schedule(capsys):
    code, out, _ = _run(
        ["cron-next", "0 0 29 2 *", "--count", "2", "--after", "2025-03-01T00:00:00"],
        capsys,
    )
    assert code == EXIT_OK
    assert out.splitlines() == ["2028-02-29T00:00:00", "2032-02-29T00:00:00"]


def test_cron_next_requires_expression(capsys):
    code, _, err = _run(["cron-next"], capsys)
    assert code == EXIT_USAGE
    assert "expression" in err


# ---------------------------------------------------------------------------
# validate-scenarios
# ---------------------------------------------------------------------------


def test_validate_scenarios_accepts_a_valid_file(scenario_file, capsys):
    code, out, err = _run(["validate-scenarios", scenario_file], capsys)
    assert code == EXIT_OK, err
    assert out.startswith("OK: 2 scenario(s) valid")


def test_validate_scenarios_lists_every_problem(tmp_path, capsys):
    path = _write(
        tmp_path / "bad.json",
        [
            {"id": "one", "goal": ""},
            {"id": "two", "goal": "fine", "max_steps": 0},
        ],
    )
    code, out, err = _run(["validate-scenarios", path], capsys)
    assert code == EXIT_FAILURE
    assert out == ""
    assert "scenario[0] (one): goal" in err
    assert "scenario[1] (two): max_steps" in err
    assert "2 problem(s) found" in err


def test_validate_scenarios_reports_invalid_json(tmp_path, capsys):
    path = _write(tmp_path / "broken.json", "[{\"id\": ")
    code, _, err = _run(["validate-scenarios", path], capsys)
    assert code == EXIT_FAILURE
    assert "invalid JSON" in err


def test_validate_scenarios_reports_missing_file(tmp_path, capsys):
    code, _, err = _run(["validate-scenarios", str(tmp_path / "absent.json")], capsys)
    assert code == EXIT_FAILURE
    assert "not found" in err


def test_validate_scenarios_requires_a_file_argument(capsys):
    code, _, err = _run(["validate-scenarios"], capsys)
    assert code == EXIT_USAGE
    assert "file" in err
