"""Offline evaluation of agents: scenarios, scorers, a harness and reports.

Typical use::

    scenarios = load_scenarios_file("evals/scenarios.json")
    summary = EvalHarness(my_agent, timeout_s=10).run(scenarios)
    print(render_markdown(summary))
    regressions = compare_to_baseline(summary, load_baseline("evals/baseline.json"))

Nothing in this package calls a model or the network.
"""

from evaluation.harness import (
    DEFAULT_TIMEOUT_S,
    EvalHarness,
    EvalSummary,
    ScenarioResult,
    ScenarioStatus,
)
from evaluation.report import (
    REPORT_SCHEMA,
    BaselineEntry,
    BaselineError,
    Regression,
    RegressionReport,
    compare_to_baseline,
    dumps_json_report,
    load_baseline,
    parse_baseline,
    render_markdown,
    render_regression_markdown,
    to_json_report,
    write_report_files,
)
from evaluation.scenarios import (
    Scenario,
    ScenarioError,
    ScenarioValidation,
    load_scenarios,
    load_scenarios_file,
    scenarios_to_records,
    validate_scenario_file,
    validate_scenario_records,
)
from evaluation.scorers import (
    DEFAULT_THRESHOLD,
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

__all__ = [
    "DEFAULT_THRESHOLD",
    "DEFAULT_TIMEOUT_S",
    "REPORT_SCHEMA",
    "BaselineEntry",
    "BaselineError",
    "EvalHarness",
    "EvalSummary",
    "Regression",
    "RegressionReport",
    "RunResult",
    "RunResultError",
    "Scenario",
    "ScenarioError",
    "ScenarioResult",
    "ScenarioScore",
    "ScenarioStatus",
    "ScenarioValidation",
    "ScoreResult",
    "ToolCall",
    "coerce_run_result",
    "compare_to_baseline",
    "dumps_json_report",
    "load_baseline",
    "load_scenarios",
    "load_scenarios_file",
    "parse_baseline",
    "render_markdown",
    "render_regression_markdown",
    "scenarios_to_records",
    "score_approval_compliance",
    "score_forbidden_tools",
    "score_keyword_coverage",
    "score_scenario",
    "score_step_budget",
    "score_tool_precision",
    "score_tool_recall",
    "to_json_report",
    "validate_scenario_file",
    "validate_scenario_records",
    "write_report_files",
]
