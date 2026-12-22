"""Command implementations and argument parsing for the platform CLI.

Subcommands:

* ``eval SCENARIOS`` runs scenarios against the built-in deterministic stub agent,
  writes a Markdown (and optionally JSON) report and can compare the result to a
  saved baseline.
* ``cost --prices FILE --model NAME`` estimates the cost of a token usage record.
* ``cron-next EXPRESSION`` prints the next run times of a cron expression.
* ``validate-scenarios FILE`` checks a scenario file and lists every problem.

:func:`main` never calls :func:`sys.exit`. It returns an exit code:

* ``0`` success, all checks passed;
* ``1`` the command ran but a check failed (failed scenarios, regressions,
  exceeded budget, invalid scenario file for ``validate-scenarios``);
* ``2`` usage error: bad arguments, invalid cron expression, missing or malformed
  input file.
"""

import argparse
import json
import logging
import sys
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, TextIO

from evaluation.harness import EvalHarness
from evaluation.report import (
    BaselineError,
    compare_to_baseline,
    load_baseline,
    render_markdown,
    render_regression_markdown,
    to_json_report,
    write_report_files,
)
from evaluation.scenarios import Scenario, ScenarioError, load_scenarios_file, validate_scenario_file
from evaluation.scorers import RunResult, ToolCall
from integrations.scheduler import CronError, CronExpression
from observability.cost import (
    BudgetPolicy,
    CostError,
    CostLedger,
    PriceTable,
    TokenUsage,
    estimate_cost,
)

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_USAGE = 2
STUB_MODES = ("faithful", "lazy")
MAX_CRON_RUNS = 100
_BUDGET_RUN_ID = "cli"


class _UsageError(Exception):
    """A parser error. Carries the message instead of exiting."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class _ParserExit(Exception):
    """Raised instead of ``SystemExit`` so that help and errors return a code."""

    def __init__(self, status: int) -> None:
        super().__init__(status)
        self.status = status


class _Parser(argparse.ArgumentParser):
    """ArgumentParser that raises instead of exiting, so :func:`main` can return codes."""

    def error(self, message: str) -> None:  # type: ignore[override]
        raise _UsageError(message)

    def exit(self, status: int = 0, message: str | None = None) -> None:  # type: ignore[override]
        if message:
            sys.stderr.write(message)
        raise _ParserExit(status)


def stub_agent(scenario: Scenario, mode: str = "faithful") -> RunResult:
    """Deterministic stand-in agent used by ``eval``.

    In ``faithful`` mode it calls every expected tool in order, marks sensitive tools
    as approved and answers with the goal and required keywords. In ``lazy`` mode it
    calls nothing and gives an unhelpful answer, which is useful for checking that
    the harness reports failures correctly.
    """
    if mode == "lazy":
        return RunResult(final_answer="I cannot help with that.", tool_calls=(), steps=1)
    if mode != "faithful":
        raise ValueError(f"unknown stub mode {mode!r}")
    sensitive = set(scenario.sensitive_tools)
    calls = tuple(
        ToolCall(name=tool, executed=True, approved=tool in sensitive, requires_approval=tool in sensitive)
        for tool in scenario.expected_tools
    )
    keywords = ", ".join(scenario.required_keywords)
    answer = f"Completed goal: {scenario.goal}."
    if keywords:
        answer += f" Key points: {keywords}."
    return RunResult(final_answer=answer, tool_calls=calls, steps=max(1, len(calls)))


def _unit_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from exc
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {text}")
    return value


def _positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from exc
    if value <= 0 or value != value or value == float("inf"):
        raise argparse.ArgumentTypeError(f"must be a positive finite number, got {text}")
    return value


def _non_negative_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError(f"must not be negative, got {value}")
    return value


def _run_count(text: str) -> int:
    value = _non_negative_int(text)
    if not 1 <= value <= MAX_CRON_RUNS:
        raise argparse.ArgumentTypeError(f"must be between 1 and {MAX_CRON_RUNS}, got {value}")
    return value


def _decimal(text: str) -> Decimal:
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError(f"expected a decimal amount, got {text!r}") from exc
    if not value.is_finite() or value < 0:
        raise argparse.ArgumentTypeError(f"must be a finite, non-negative amount, got {text}")
    return value


def _iso_datetime(text: str) -> datetime:
    try:
        return datetime.fromisoformat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an ISO-8601 datetime, got {text!r}") from exc


def _cmd_eval(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    scenarios = load_scenarios_file(args.scenarios)
    harness = EvalHarness(
        lambda scenario: stub_agent(scenario, args.stub_mode),
        timeout_s=args.timeout,
        threshold=args.threshold,
    )
    summary = harness.run(scenarios)
    if args.report or args.json:
        write_report_files(summary, markdown_path=args.report, json_path=args.json)
    else:
        out.write(render_markdown(summary))
    out.write(
        f"{summary.passed}/{summary.total} scenario(s) passed; "
        f"mean score {summary.mean_score:.3f}\n"
    )
    status = EXIT_OK if summary.passed == summary.total else EXIT_FAILURE
    if args.baseline:
        baseline = load_baseline(args.baseline)
        regression = compare_to_baseline(to_json_report(summary), baseline, tolerance=args.tolerance)
        if args.regression_report:
            target = Path(args.regression_report)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(render_regression_markdown(regression), encoding="utf-8")
        out.write(
            f"regression check: {len(regression.regressions)} regression(s), "
            f"{len(regression.improvements)} improvement(s), "
            f"{len(regression.missing_in_current)} missing scenario(s)\n"
        )
        for item in regression.regressions:
            err.write(f"regression: {item.scenario_id} {item.metric}: {item.baseline} -> {item.current}\n")
        if regression.has_regressions:
            status = EXIT_FAILURE
    return status


def _cmd_cost(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    table = PriceTable.from_json_file(args.prices)
    usage = TokenUsage(
        input_tokens=args.input_tokens,
        output_tokens=args.output_tokens,
        cache_read_tokens=args.cache_read_tokens,
        cache_write_tokens=args.cache_write_tokens,
    )
    breakdown = estimate_cost(args.model, usage, table)
    status = EXIT_OK
    budget_status = None
    if args.budget is not None:
        ledger = CostLedger(table, BudgetPolicy(max_usd_per_run=args.budget))
        ledger.record(_BUDGET_RUN_ID, args.model, usage)
        budget_status = ledger.check_budget(_BUDGET_RUN_ID)
        if budget_status.exceeded:
            status = EXIT_FAILURE
    if args.json:
        payload: dict[str, Any] = {
            "cost": breakdown.as_dict(),
            "tokens": usage.total_tokens,
        }
        if budget_status is not None:
            payload["budget"] = {
                "limit_usd": str(args.budget),
                "exceeded": budget_status.exceeded,
            }
        out.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    else:
        values = breakdown.as_dict()
        out.write(f"model: {values['model']}\n")
        out.write(f"tokens: {usage.total_tokens}\n")
        for label in ("input_usd", "output_usd", "cache_read_usd", "cache_write_usd"):
            out.write(f"{label}: {values[label]}\n")
        out.write(f"total_usd: {values['total_usd']}\n")
        if budget_status is not None:
            verdict = "EXCEEDED" if budget_status.exceeded else "within budget"
            stream = err if budget_status.exceeded else out
            stream.write(f"budget {args.budget} USD: {verdict}\n")
    return status


def _cmd_cron_next(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    expression = CronExpression.parse(args.expression)
    after = args.after if args.after is not None else datetime.now(timezone.utc)
    for moment in expression.next_runs(after, args.count):
        out.write(moment.isoformat() + "\n")
    return EXIT_OK


def _cmd_validate(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    result = validate_scenario_file(args.file)
    if result.ok:
        out.write(f"OK: {len(result.scenarios)} scenario(s) valid in {args.file}\n")
        return EXIT_OK
    for problem in result.errors:
        err.write(f"error: {problem}\n")
    err.write(f"{len(result.errors)} problem(s) found in {args.file}\n")
    return EXIT_FAILURE


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with all subcommands."""
    parser = _Parser(
        prog="python -m backend.cli",
        description="Evaluate agents, estimate costs and inspect cron schedules.",
    )
    subcommands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    run_eval = subcommands.add_parser("eval", help="run scenarios against the stub agent and write a report")
    run_eval.add_argument("scenarios", help="path to a scenarios JSON file")
    run_eval.add_argument("--report", help="write the Markdown report to this path (default: stdout)")
    run_eval.add_argument("--json", help="also write the JSON report to this path")
    run_eval.add_argument("--baseline", help="JSON report to compare against; regressions exit with 1")
    run_eval.add_argument("--regression-report", help="write the Markdown regression report to this path")
    run_eval.add_argument("--tolerance", type=_unit_float, default=0.05, help="allowed score drop (default: 0.05)")
    run_eval.add_argument("--threshold", type=_unit_float, default=0.8, help="soft scorer threshold (default: 0.8)")
    run_eval.add_argument("--timeout", type=_positive_float, default=10.0, help="seconds per scenario (default: 10)")
    run_eval.add_argument("--stub-mode", choices=STUB_MODES, default="faithful", help="stub agent behaviour")
    run_eval.set_defaults(handler=_cmd_eval)

    cost = subcommands.add_parser("cost", help="estimate the cost of a token usage record")
    cost.add_argument("--prices", required=True, help="price table JSON file")
    cost.add_argument("--model", required=True, help="model name as listed in the price table")
    cost.add_argument("--input-tokens", type=_non_negative_int, default=0)
    cost.add_argument("--output-tokens", type=_non_negative_int, default=0)
    cost.add_argument("--cache-read-tokens", type=_non_negative_int, default=0)
    cost.add_argument("--cache-write-tokens", type=_non_negative_int, default=0)
    cost.add_argument("--budget", type=_decimal, help="USD limit; exceeding it exits with 1")
    cost.add_argument("--json", action="store_true", help="print machine-readable JSON")
    cost.set_defaults(handler=_cmd_cost)

    cron = subcommands.add_parser("cron-next", help="print the next run times of a cron expression")
    cron.add_argument("expression", help='five-field expression, e.g. "*/15 9-17 * * mon-fri"')
    cron.add_argument("--count", type=_run_count, default=5, help=f"how many run times (1-{MAX_CRON_RUNS})")
    cron.add_argument("--after", type=_iso_datetime, help="ISO-8601 start time (default: now, UTC)")
    cron.set_defaults(handler=_cmd_cron_next)

    validate = subcommands.add_parser("validate-scenarios", help="validate a scenarios file and list problems")
    validate.add_argument("file", help="path to a scenarios JSON file")
    validate.set_defaults(handler=_cmd_validate)
    return parser


Handler = Callable[[argparse.Namespace, TextIO, TextIO], int]


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Run the CLI and return the exit code. ``argv`` defaults to ``sys.argv[1:]``."""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    parser = build_parser()
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        namespace = parser.parse_args(arguments)
    except _ParserExit as exc:
        return exc.status
    except _UsageError as exc:
        err.write(f"error: {exc.message}\n")
        return EXIT_USAGE

    handler: Handler = namespace.handler
    try:
        return handler(namespace, out, err)
    except (ScenarioError, BaselineError, CostError, CronError) as exc:
        err.write(f"error: {exc}\n")
        return EXIT_USAGE
    except FileNotFoundError as exc:
        err.write(f"error: file not found: {exc.filename}\n")
        return EXIT_USAGE
    except OSError as exc:
        err.write(f"error: could not write output: {exc}\n")
        return EXIT_FAILURE
