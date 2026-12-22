"""Render evaluation results and detect regressions against a saved baseline.

Three outputs are supported:

* :func:`render_markdown` produces a human-readable report with a results table,
  failure details and scorer averages.
* :func:`to_json_report` produces a stable JSON document. Saving it creates a
  baseline file that later runs can be compared against.
* :func:`compare_to_baseline` flags scenarios whose overall score or individual
  scorer value dropped by more than a configurable tolerance, and scenarios whose
  status went from ``passed`` to anything else.
"""

import json
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evaluation.harness import EvalSummary, ScenarioResult

logger = logging.getLogger(__name__)

REPORT_SCHEMA = "agent-eval-report/v1"
_VALID_STATUSES = ("passed", "failed", "error", "timeout")
_SCORE_DECIMALS = 6
_EPSILON = 1e-9


class BaselineError(ValueError):
    """Raised when a baseline or report document has an unexpected structure."""


@dataclass(frozen=True)
class BaselineEntry:
    """The saved outcome of one scenario."""

    scenario_id: str
    status: str
    overall: float
    scores: dict[str, float]


@dataclass(frozen=True)
class Regression:
    """A metric that dropped more than the tolerance, or a status that worsened.

    ``delta`` is ``current - baseline`` for numeric metrics and ``None`` for status
    changes.
    """

    scenario_id: str
    metric: str
    baseline: float | str
    current: float | str
    delta: float | None


@dataclass(frozen=True)
class RegressionReport:
    """Comparison of a current run with a baseline."""

    tolerance: float
    regressions: tuple[Regression, ...]
    improvements: tuple[Regression, ...]
    missing_in_current: tuple[str, ...]
    new_in_current: tuple[str, ...]
    baseline_pass_rate: float
    current_pass_rate: float

    @property
    def has_regressions(self) -> bool:
        """True when any metric regressed or a baseline scenario disappeared."""
        return bool(self.regressions or self.missing_in_current)


def _round(value: float) -> float:
    return round(float(value), _SCORE_DECIMALS)


def _result_to_dict(result: ScenarioResult) -> dict[str, Any]:
    scores: dict[str, float] = {}
    reasons: dict[str, str] = {}
    if result.score is not None:
        for item in result.score.scores:
            scores[item.name] = _round(item.score)
            reasons[item.name] = item.reason
    tool_calls: list[str] = []
    steps: int | None = None
    if result.run is not None:
        tool_calls = result.run.executed_tool_names()
        steps = result.run.step_count
    return {
        "scenario_id": result.scenario_id,
        "status": result.status,
        "overall": _round(result.overall),
        "duration_s": _round(result.duration_s),
        "error": result.error,
        "steps": steps,
        "tool_calls": tool_calls,
        "scores": scores,
        "reasons": reasons,
    }


def to_json_report(summary: EvalSummary) -> dict[str, Any]:
    """Build the JSON-compatible report document for a summary."""
    return {
        "schema": REPORT_SCHEMA,
        "summary": {
            "total": summary.total,
            "passed": summary.passed,
            "failed": summary.failed,
            "errors": summary.errors,
            "timeouts": summary.timeouts,
            "pass_rate": _round(summary.pass_rate),
            "mean_score": _round(summary.mean_score),
            "threshold": _round(summary.threshold),
            "duration_s": _round(summary.duration_s),
            "scorer_means": {name: _round(value) for name, value in summary.scorer_means().items()},
        },
        "results": [_result_to_dict(result) for result in summary.results],
    }


def dumps_json_report(summary: EvalSummary) -> str:
    """Serialize the JSON report with stable key order and a trailing newline."""
    return json.dumps(to_json_report(summary), indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def render_markdown(summary: EvalSummary, *, title: str = "Agent evaluation report") -> str:
    """Render a Markdown report with a results table, failure details and scorer means."""
    lines = [
        f"# {_cell(title)}",
        "",
        f"- Scenarios: {summary.total}",
        f"- Passed: {summary.passed}",
        f"- Failed: {summary.failed}",
        f"- Errors: {summary.errors}",
        f"- Timeouts: {summary.timeouts}",
        f"- Pass rate: {summary.pass_rate:.1%}",
        f"- Mean score: {summary.mean_score:.3f} (threshold {summary.threshold:.2f})",
        f"- Duration: {summary.duration_s:.3f}s",
        "",
        "## Results",
        "",
        "| Scenario | Status | Score | Steps | Tools called | Notes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for result in summary.results:
        steps = "-" if result.run is None else str(result.run.step_count)
        tools = "-" if result.run is None else ", ".join(result.run.executed_tool_names()) or "none"
        notes = result.error or ("all checks met" if result.status == "passed" else "see failures")
        lines.append(
            f"| {_cell(result.scenario_id)} | {result.status} | {result.overall:.3f} "
            f"| {steps} | {_cell(tools)} | {_cell(notes)} |"
        )

    problems = [result for result in summary.results if result.status != "passed"]
    if problems:
        lines.extend(["", "## Failures", ""])
        for result in problems:
            lines.append(f"### {_cell(result.scenario_id)} ({result.status})")
            if result.error:
                lines.append(f"- {_cell(result.error)}")
            if result.score is not None:
                for item in result.score.scores:
                    if not item.passed:
                        lines.append(f"- {item.name}: {_cell(item.reason)} (score {item.score:.3f})")
            lines.append("")

    means = summary.scorer_means()
    if means:
        lines.extend(["", "## Scorer averages", "", "| Scorer | Mean |", "| --- | --- |"])
        lines.extend(f"| {_cell(name)} | {value:.3f} |" for name, value in means.items())
    return "\n".join(lines).rstrip() + "\n"


def write_report_files(
    summary: EvalSummary,
    *,
    markdown_path: str | Path | None = None,
    json_path: str | Path | None = None,
) -> list[Path]:
    """Write the Markdown and/or JSON report, creating parent directories. Returns written paths."""
    written: list[Path] = []
    if markdown_path is not None:
        target = Path(markdown_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render_markdown(summary), encoding="utf-8")
        written.append(target)
    if json_path is not None:
        target = Path(json_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(dumps_json_report(summary), encoding="utf-8")
        written.append(target)
    return written


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise BaselineError(f"{where} must be a finite number, got {value!r}")
    if not 0.0 <= float(value) <= 1.0:
        raise BaselineError(f"{where} must be within [0, 1], got {value!r}")
    return float(value)


def parse_baseline(data: Any) -> dict[str, BaselineEntry]:
    """Validate a report or baseline document and index its results by scenario id."""
    if not isinstance(data, Mapping):
        raise BaselineError("baseline must be a JSON object")
    schema = data.get("schema")
    if schema is not None and schema != REPORT_SCHEMA:
        raise BaselineError(f"unsupported baseline schema {schema!r}; expected {REPORT_SCHEMA!r}")
    results = data.get("results")
    if not isinstance(results, list):
        raise BaselineError('baseline must contain a "results" list')
    entries: dict[str, BaselineEntry] = {}
    for index, item in enumerate(results):
        if not isinstance(item, Mapping):
            raise BaselineError(f"results[{index}] must be an object")
        scenario_id = item.get("scenario_id")
        if not isinstance(scenario_id, str) or not scenario_id:
            raise BaselineError(f"results[{index}].scenario_id must be a non-empty string")
        if scenario_id in entries:
            raise BaselineError(f"duplicate scenario_id {scenario_id!r} in baseline")
        status = item.get("status")
        if status not in _VALID_STATUSES:
            raise BaselineError(f"{scenario_id}: status must be one of {', '.join(_VALID_STATUSES)}")
        overall = _number(item.get("overall"), f"{scenario_id}.overall")
        raw_scores = item.get("scores", {}) or {}
        if not isinstance(raw_scores, Mapping):
            raise BaselineError(f"{scenario_id}.scores must be an object")
        scores = {
            str(name): _number(value, f"{scenario_id}.scores.{name}") for name, value in raw_scores.items()
        }
        entries[scenario_id] = BaselineEntry(scenario_id, status, overall, scores)
    return entries


def load_baseline(path: str | Path) -> dict[str, BaselineEntry]:
    """Read and validate a baseline JSON file."""
    source = Path(path)
    if not source.is_file():
        raise BaselineError(f"baseline file not found: {source}")
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BaselineError(f"{source} is not valid JSON: {exc.msg} (line {exc.lineno})") from exc
    return parse_baseline(data)


def _pass_rate(entries: Mapping[str, BaselineEntry]) -> float:
    if not entries:
        return 0.0
    return sum(1 for entry in entries.values() if entry.status == "passed") / len(entries)


def compare_to_baseline(
    current: EvalSummary | Mapping[str, Any],
    baseline: Mapping[str, Any] | dict[str, BaselineEntry],
    *,
    tolerance: float = 0.05,
) -> RegressionReport:
    """Compare a current run with a baseline.

    A numeric metric is a regression when it dropped by strictly more than
    ``tolerance``. A drop of exactly ``tolerance`` is accepted. Status changes from
    ``passed`` to any other status are always regressions. Scenarios present in
    the baseline but absent from the current run are reported as missing, which
    also counts as a regression.
    """
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not 0.0 <= tolerance <= 1.0:
        raise ValueError(f"tolerance must be within [0, 1], got {tolerance!r}")
    current_document = to_json_report(current) if isinstance(current, EvalSummary) else current
    current_entries = parse_baseline(current_document)
    baseline_entries = (
        dict(baseline)
        if baseline and all(isinstance(value, BaselineEntry) for value in baseline.values())
        else parse_baseline(baseline)
    )

    regressions: list[Regression] = []
    improvements: list[Regression] = []

    def compare(scenario_id: str, metric: str, before: float, after: float) -> None:
        delta = after - before
        if before - after > tolerance + _EPSILON:
            regressions.append(Regression(scenario_id, metric, _round(before), _round(after), _round(delta)))
        elif after - before > tolerance + _EPSILON:
            improvements.append(Regression(scenario_id, metric, _round(before), _round(after), _round(delta)))

    shared = sorted(set(baseline_entries) & set(current_entries))
    for scenario_id in shared:
        old = baseline_entries[scenario_id]
        new = current_entries[scenario_id]
        if old.status == "passed" and new.status != "passed":
            regressions.append(Regression(scenario_id, "status", old.status, new.status, None))
        compare(scenario_id, "overall", old.overall, new.overall)
        for name in sorted(old.scores):
            if name in new.scores:
                compare(scenario_id, name, old.scores[name], new.scores[name])

    missing = tuple(sorted(set(baseline_entries) - set(current_entries)))
    new_ids = tuple(sorted(set(current_entries) - set(baseline_entries)))
    return RegressionReport(
        tolerance=float(tolerance),
        regressions=tuple(regressions),
        improvements=tuple(improvements),
        missing_in_current=missing,
        new_in_current=new_ids,
        baseline_pass_rate=_round(_pass_rate(baseline_entries)),
        current_pass_rate=_round(_pass_rate(current_entries)),
    )


def render_regression_markdown(report: RegressionReport) -> str:
    """Render a regression report as Markdown."""
    verdict = "REGRESSIONS FOUND" if report.has_regressions else "no regressions"
    lines = [
        "# Regression check",
        "",
        f"- Verdict: {verdict}",
        f"- Tolerance: {report.tolerance:.3f}",
        f"- Pass rate: {report.baseline_pass_rate:.1%} -> {report.current_pass_rate:.1%}",
    ]
    if report.regressions:
        lines.extend(["", "## Regressions", "", "| Scenario | Metric | Baseline | Current | Delta |", "| --- | --- | --- | --- | --- |"])
        for item in report.regressions:
            delta = "-" if item.delta is None else f"{item.delta:+.3f}"
            lines.append(
                f"| {_cell(item.scenario_id)} | {_cell(item.metric)} | {_cell(str(item.baseline))} "
                f"| {_cell(str(item.current))} | {delta} |"
            )
    if report.improvements:
        lines.extend(["", "## Improvements", ""])
        lines.extend(
            f"- {_cell(item.scenario_id)} {_cell(item.metric)}: {item.baseline:.3f} -> {item.current:.3f}"
            for item in report.improvements
        )
    if report.missing_in_current:
        lines.extend(["", "## Missing from current run", ""])
        lines.extend(f"- {_cell(name)}" for name in report.missing_in_current)
    if report.new_in_current:
        lines.extend(["", "## New scenarios (not in baseline)", ""])
        lines.extend(f"- {_cell(name)}" for name in report.new_in_current)
    return "\n".join(lines) + "\n"
