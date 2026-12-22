"""Tests for backend/planning: DAG, budget, async executor and plan construction."""

import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from planning.budget import Budget, BudgetExhaustedError, BudgetLimits  # noqa: E402
from planning.dag import (  # noqa: E402
    DAG,
    CycleError,
    DuplicateTaskError,
    MissingDependencyError,
    UnknownTaskError,
)
from planning.executor import (  # noqa: E402
    Executor,
    RetryPolicy,
    TaskStatus,
    TaskTimeoutError,
)
from planning.planner import (  # noqa: E402
    PlanValidationError,
    build_plan,
    decompose_goal,
    plan_from_goal,
    task_title,
)


class FakeClock:
    """Manually advanced clock for deterministic time-based tests."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


async def _no_sleep(_delay: float) -> None:
    return None


def _chain(*names: str) -> DAG:
    dag = DAG()
    previous: list[str] = []
    for name in names:
        dag.add_task(name, previous)
        previous = [name]
    return dag


# ---------------------------------------------------------------- DAG


def test_add_and_lookup_keeps_insertion_order_and_collapses_duplicate_deps():
    dag = DAG()
    dag.add_task("fetch")
    task = dag.add_task("parse", ["fetch", "fetch"], payload={"kind": "text"})
    assert dag.ids == ["fetch", "parse"]
    assert task.dependencies == ("fetch",)
    assert dag.get("parse").payload == {"kind": "text"}
    assert "parse" in dag and "ghost" not in dag
    assert len(dag) == 2
    assert [t.id for t in dag] == ["fetch", "parse"]


def test_payload_is_copied_so_later_mutation_does_not_leak_in():
    source = {"tags": ["a"]}
    dag = DAG()
    dag.add_task("job", payload=source)
    source["tags"].append("b")
    source["new"] = True
    assert dag.get("job").payload == {"tags": ["a", "b"]}


def test_duplicate_and_invalid_task_ids_are_rejected():
    dag = DAG()
    dag.add_task("a")
    with pytest.raises(DuplicateTaskError):
        dag.add_task("a")
    for bad in ["", "has space", "-leading-dash", 7, "x" * 200]:
        with pytest.raises(ValueError):
            dag.add_task(bad)


def test_bare_string_dependencies_are_a_type_error():
    dag = DAG()
    with pytest.raises(TypeError):
        dag.add_task("a", "b")


def test_self_dependency_is_reported_as_cycle_immediately():
    dag = DAG()
    with pytest.raises(CycleError) as info:
        dag.add_task("loop", ["loop"])
    assert info.value.cycle == ["loop", "loop"]


def test_unknown_task_lookup_raises():
    with pytest.raises(UnknownTaskError):
        DAG().get("nothing")


def test_missing_dependencies_are_all_reported_at_once():
    dag = DAG()
    dag.add_task("b", ["ghost"])
    dag.add_task("c", ["ghost", "phantom"])
    dag.add_task("d")
    with pytest.raises(MissingDependencyError) as info:
        dag.validate()
    assert info.value.missing == {"b": ["ghost"], "c": ["ghost", "phantom"]}
    assert "'c' needs 'ghost', 'phantom'" in str(info.value)


def test_forward_references_are_fine_once_the_dependency_exists():
    dag = DAG()
    dag.add_task("late", ["early"])
    dag.add_task("early")
    dag.validate()
    assert dag.topological_order() == ["early", "late"]


def test_three_node_cycle_is_detected_and_reported_as_closed_path():
    dag = DAG()
    dag.add_task("a", ["c"])
    dag.add_task("b", ["a"])
    dag.add_task("c", ["b"])
    cycle = dag.find_cycle()
    assert cycle is not None
    assert cycle[0] == cycle[-1]
    assert set(cycle) == {"a", "b", "c"}
    with pytest.raises(CycleError):
        dag.topological_order()


def test_cycle_behind_an_independent_root_is_still_found():
    dag = DAG()
    dag.add_task("free")
    dag.add_task("p", ["q"])
    dag.add_task("q", ["p"])
    with pytest.raises(CycleError) as info:
        dag.validate()
    assert set(info.value.cycle) == {"p", "q"}


def test_topological_order_is_deterministic_with_insertion_tie_break():
    dag = DAG()
    dag.add_task("root")
    dag.add_task("left", ["root"])
    dag.add_task("right", ["root"])
    dag.add_task("join", ["left", "right"])
    assert dag.topological_order() == ["root", "left", "right", "join"]
    assert dag.levels() == [["root"], ["left", "right"], ["join"]]
    assert dag.critical_path() == ["root", "left", "join"]


def test_ready_set_follows_settled_tasks():
    dag = DAG()
    dag.add_task("root")
    dag.add_task("left", ["root"])
    dag.add_task("right", ["root"])
    dag.add_task("join", ["left", "right"])
    assert dag.ready([]) == ["root"]
    assert dag.ready(["root"]) == ["left", "right"]
    assert dag.ready(["root", "left"]) == ["right"]
    assert dag.ready(["root", "left", "right"]) == ["join"]
    assert dag.ready(["root", "left", "right", "join"]) == []


def test_blocked_by_and_transitive_dependents():
    dag = _chain("a", "b", "c", "d")
    dag.add_task("side", ["a"])
    assert dag.dependents_of("a") == ["b", "side"]
    assert dag.transitive_dependents("a") == {"b", "c", "d", "side"}
    assert dag.blocked_by(["b"]) == {"c", "d"}
    assert dag.blocked_by(["b", "side"]) == {"c", "d"}
    with pytest.raises(UnknownTaskError):
        dag.transitive_dependents("zzz")


def test_invalid_scheduling_options_are_rejected():
    dag = DAG()
    with pytest.raises(ValueError):
        dag.add_task("t1", timeout=0)
    with pytest.raises(ValueError):
        dag.add_task("t2", timeout=True)
    with pytest.raises(ValueError):
        dag.add_task("t3", max_retries=-1)
    with pytest.raises(ValueError):
        dag.add_task("t4", required="yes")


def test_critical_path_of_empty_graph_is_empty():
    assert DAG().critical_path() == []
    assert DAG().levels() == []


# ---------------------------------------------------------------- Budget


def test_budget_consumes_until_limit_then_refuses_without_mutating():
    budget = Budget(BudgetLimits(max_steps=2))
    assert budget.consume("steps") == 1
    assert budget.consume("steps") == 0
    with pytest.raises(BudgetExhaustedError) as info:
        budget.consume("steps")
    assert info.value.resource == "steps"
    assert info.value.limit == 2
    assert budget.used("steps") == 2
    assert budget.exhausted()


def test_bulk_charge_that_does_not_fit_is_refused_entirely():
    budget = Budget(BudgetLimits(max_tool_calls=5))
    budget.consume("tool_calls", 3)
    with pytest.raises(BudgetExhaustedError):
        budget.consume("tool_calls", 3)
    assert budget.used("tool_calls") == 3
    assert budget.remaining("tool_calls") == 2


def test_unlimited_resources_report_none():
    budget = Budget()
    assert budget.consume("steps") is None
    assert budget.remaining("tool_calls") is None
    assert budget.remaining_seconds() is None
    assert not budget.exhausted()


def test_time_limit_uses_injected_clock():
    clock = FakeClock()
    budget = Budget(BudgetLimits(max_seconds=5), clock=clock)
    clock.now = 4.0
    budget.consume("steps")
    assert budget.remaining_seconds() == pytest.approx(1.0)
    clock.now = 5.5
    with pytest.raises(BudgetExhaustedError) as info:
        budget.consume("steps")
    assert info.value.resource == "time"
    assert budget.exhausted()
    assert budget.remaining_seconds() == 0.0


def test_budget_validation_and_snapshot():
    with pytest.raises(ValueError):
        BudgetLimits(max_steps=-1)
    with pytest.raises(ValueError):
        BudgetLimits(max_steps=1.5)
    with pytest.raises(ValueError):
        BudgetLimits(max_seconds=True)
    budget = Budget(BudgetLimits(max_steps=3))
    with pytest.raises(ValueError):
        budget.consume("memory")
    with pytest.raises(ValueError):
        budget.consume("steps", 0)
    budget.consume("steps")
    snap = budget.snapshot()
    assert snap["steps_used"] == 1
    assert snap["steps_remaining"] == 2
    assert snap["tool_calls_remaining"] is None


# ---------------------------------------------------------------- RetryPolicy


def test_retry_policy_backoff_is_exponential_capped_and_jittered():
    policy = RetryPolicy(max_retries=5, base_delay=1.0, max_delay=10.0, multiplier=2.0, jitter=0.0)
    assert [policy.delay_for(n) for n in (1, 2, 3, 4, 5)] == [1.0, 2.0, 4.0, 8.0, 10.0]

    jittered = RetryPolicy(base_delay=1.0, max_delay=100.0, multiplier=1.0, jitter=0.5)
    assert jittered.delay_for(1, rng=lambda: 0.0) == pytest.approx(0.5)
    assert jittered.delay_for(1, rng=lambda: 0.5) == pytest.approx(1.0)
    assert jittered.delay_for(1, rng=lambda: 1.0) == pytest.approx(1.5)

    with pytest.raises(ValueError):
        jittered.delay_for(1, rng=lambda: 1.5)
    with pytest.raises(ValueError):
        jittered.delay_for(0)


def test_retry_policy_handles_huge_attempt_numbers_without_overflow():
    policy = RetryPolicy(base_delay=1.0, max_delay=5.0, multiplier=10.0, jitter=0.0)
    assert policy.delay_for(5000) == 5.0
    zero = RetryPolicy(base_delay=0.0, max_delay=5.0, jitter=0.5)
    assert zero.delay_for(3, rng=lambda: 0.9) == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_retries": -1},
        {"max_retries": True},
        {"base_delay": -0.1},
        {"base_delay": 2.0, "max_delay": 1.0},
        {"multiplier": 0.5},
        {"jitter": 2.0},
        {"retry_on": ()},
        {"retry_on": ("ValueError",)},
    ],
)
def test_retry_policy_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        RetryPolicy(**kwargs)


def test_executor_rejects_bad_settings():
    with pytest.raises(ValueError):
        Executor(max_concurrency=0)
    with pytest.raises(ValueError):
        Executor(default_timeout=0)
    with pytest.raises(TypeError):
        Executor(retry_policy="fast")


# ---------------------------------------------------------------- Executor


def test_dependents_receive_upstream_results_and_report_keeps_graph_order():
    dag = _chain("a", "b")
    dag.add_task("c", ["a", "b"])
    seen: dict[str, dict] = {}

    async def handler(task, deps):
        seen[task.id] = dict(deps)
        return f"{task.id}-done"

    report = asyncio.run(Executor().run(dag, handler))
    assert report.ok
    assert seen["c"] == {"a": "a-done", "b": "b-done"}
    assert report.results() == {"a": "a-done", "b": "b-done", "c": "c-done"}
    assert list(report.outcomes) == ["a", "b", "c"]
    assert report.outcomes["c"].attempts == 1
    assert report.errors() == {}


def test_synchronous_handlers_are_supported():
    dag = DAG()
    dag.add_task("double", payload={"n": 21})

    def handler(task, deps):
        return task.payload["n"] * 2

    report = asyncio.run(Executor().run(dag, handler))
    assert report.outcomes["double"].result == 42


def test_concurrency_limit_is_never_exceeded_but_is_used():
    dag = DAG()
    for index in range(6):
        dag.add_task(f"t{index}")
    state = {"running": 0, "peak": 0}

    async def handler(task, deps):
        state["running"] += 1
        state["peak"] = max(state["peak"], state["running"])
        for _ in range(3):
            await asyncio.sleep(0)
        state["running"] -= 1
        return task.id

    report = asyncio.run(Executor(max_concurrency=2).run(dag, handler))
    assert report.ok
    assert state["peak"] == 2


def test_retries_back_off_and_eventually_succeed():
    dag = DAG()
    dag.add_task("flaky")
    attempts = {"count": 0}
    delays: list[float] = []

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    async def handler(task, deps):
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise ConnectionError("transient")
        return "ok"

    policy = RetryPolicy(max_retries=3, base_delay=1.0, max_delay=10.0, jitter=0.0, retry_on=(ConnectionError,))
    report = asyncio.run(Executor(retry_policy=policy, sleep=record_sleep).run(dag, handler))
    outcome = report.outcomes["flaky"]
    assert outcome.succeeded
    assert outcome.attempts == 3
    assert delays == [1.0, 2.0]


def test_retries_exhausted_marks_failure_with_error_details():
    dag = DAG()
    dag.add_task("doomed")
    calls = {"count": 0}

    async def handler(task, deps):
        calls["count"] += 1
        raise ValueError("bad payload")

    policy = RetryPolicy(max_retries=2, base_delay=0.0, jitter=0.0)
    report = asyncio.run(Executor(retry_policy=policy, sleep=_no_sleep).run(dag, handler))
    outcome = report.outcomes["doomed"]
    assert outcome.status is TaskStatus.FAILED
    assert outcome.attempts == 3
    assert calls["count"] == 3
    assert outcome.error == "bad payload"
    assert outcome.error_type == "ValueError"
    assert isinstance(outcome.exception, ValueError)
    assert report.errors() == {"doomed": "bad payload"}


def test_non_retryable_errors_fail_on_first_attempt():
    dag = DAG()
    dag.add_task("strict", max_retries=5)

    async def handler(task, deps):
        raise KeyError("missing")

    policy = RetryPolicy(max_retries=5, retry_on=(ConnectionError,))
    report = asyncio.run(Executor(retry_policy=policy, sleep=_no_sleep).run(dag, handler))
    assert report.outcomes["strict"].attempts == 1
    assert report.outcomes["strict"].status is TaskStatus.FAILED


def test_per_task_retry_override_beats_executor_default():
    dag = DAG()
    dag.add_task("no-retry", max_retries=0)
    dag.add_task("retry-once", max_retries=1)
    counts = {"no-retry": 0, "retry-once": 0}

    async def handler(task, deps):
        counts[task.id] += 1
        raise RuntimeError("nope")

    policy = RetryPolicy(max_retries=4, base_delay=0.0, jitter=0.0)
    report = asyncio.run(Executor(retry_policy=policy, sleep=_no_sleep).run(dag, handler))
    assert counts == {"no-retry": 1, "retry-once": 2}
    assert report.outcomes["no-retry"].attempts == 1


def test_timeout_marks_task_timed_out_after_retries():
    dag = DAG()
    dag.add_task("slow", timeout=0.01)
    calls = {"count": 0}

    async def handler(task, deps):
        calls["count"] += 1
        await asyncio.sleep(5)

    policy = RetryPolicy(max_retries=1, base_delay=0.0, jitter=0.0)
    report = asyncio.run(Executor(retry_policy=policy, sleep=_no_sleep).run(dag, handler))
    outcome = report.outcomes["slow"]
    assert outcome.status is TaskStatus.TIMED_OUT
    assert outcome.attempts == 2
    assert calls["count"] == 2
    assert "timed out" in outcome.error
    assert outcome.error_type == "TaskTimeoutError"


def test_handler_raising_timeout_error_is_a_plain_failure_not_a_timeout():
    dag = DAG()
    dag.add_task("upstream")

    async def handler(task, deps):
        raise TimeoutError("remote service did not answer")

    report = asyncio.run(Executor().run(dag, handler))
    assert report.outcomes["upstream"].status is TaskStatus.FAILED


def test_default_timeout_applies_when_task_has_none():
    dag = DAG()
    dag.add_task("hangs")

    async def handler(task, deps):
        await asyncio.sleep(5)

    report = asyncio.run(Executor(default_timeout=0.01).run(dag, handler))
    assert report.outcomes["hangs"].status is TaskStatus.TIMED_OUT
    assert report.outcomes["hangs"].error_type == TaskTimeoutError.__name__


def test_required_failure_cancels_dependents_but_not_unrelated_tasks():
    dag = DAG()
    dag.add_task("fetch")
    dag.add_task("parse", ["fetch"])
    dag.add_task("store", ["parse"])
    dag.add_task("other")

    async def handler(task, deps):
        if task.id == "fetch":
            raise RuntimeError("network down")
        return task.id

    report = asyncio.run(Executor().run(dag, handler))
    assert report.outcomes["fetch"].status is TaskStatus.FAILED
    assert report.with_status(TaskStatus.CANCELLED) == ["parse", "store"]
    assert "required dependency 'fetch' failed" in report.outcomes["parse"].error
    assert "dependency 'parse' was cancelled" in report.outcomes["store"].error
    assert report.outcomes["other"].succeeded
    assert not report.ok


def test_optional_failure_does_not_block_dependents():
    dag = DAG()
    dag.add_task("enrich", required=False)
    dag.add_task("publish", ["enrich"])
    seen: dict[str, dict] = {}

    async def handler(task, deps):
        seen[task.id] = dict(deps)
        if task.id == "enrich":
            raise RuntimeError("optional enrichment failed")
        return "published"

    report = asyncio.run(Executor().run(dag, handler))
    assert report.outcomes["enrich"].status is TaskStatus.FAILED
    assert report.outcomes["publish"].succeeded
    assert seen["publish"] == {}


def test_cancellation_still_propagates_through_an_optional_task():
    dag = DAG()
    dag.add_task("fetch")
    dag.add_task("enrich", ["fetch"], required=False)
    dag.add_task("publish", ["enrich"])

    async def handler(task, deps):
        if task.id == "fetch":
            raise RuntimeError("boom")
        return task.id

    report = asyncio.run(Executor().run(dag, handler))
    assert report.outcomes["enrich"].status is TaskStatus.CANCELLED
    assert report.outcomes["publish"].status is TaskStatus.CANCELLED


def test_budget_stops_dispatch_and_cancels_remaining_tasks():
    dag = _chain("a", "b", "c")
    budget = Budget(BudgetLimits(max_steps=1))
    report = asyncio.run(Executor().run(dag, lambda task, deps: task.id, budget=budget))
    assert report.outcomes["a"].succeeded
    assert report.with_status(TaskStatus.CANCELLED) == ["b", "c"]
    assert report.budget_exhausted
    assert "budget" in report.outcomes["b"].error


def test_invalid_graph_is_rejected_before_any_handler_runs():
    dag = DAG()
    dag.add_task("a", ["missing"])
    calls: list[str] = []

    async def handler(task, deps):
        calls.append(task.id)

    with pytest.raises(MissingDependencyError):
        asyncio.run(Executor().run(dag, handler))
    assert calls == []


def test_empty_graph_produces_an_empty_ok_report():
    report = asyncio.run(Executor().run(DAG(), lambda task, deps: None))
    assert report.outcomes == {}
    assert report.ok


def test_cancelling_the_run_cancels_running_attempts():
    dag = DAG()
    dag.add_task("long")
    cleaned: list[str] = []

    async def handler(task, deps):
        try:
            await asyncio.sleep(30)
        finally:
            cleaned.append(task.id)

    async def scenario():
        await asyncio.wait_for(Executor().run(dag, handler), timeout=0.05)

    with pytest.raises(TimeoutError):
        asyncio.run(scenario())
    assert cleaned == ["long"]


def test_run_rejects_non_callable_handler_and_wrong_budget_type():
    with pytest.raises(TypeError):
        asyncio.run(Executor().run(DAG(), "not callable"))
    with pytest.raises(TypeError):
        asyncio.run(Executor().run(DAG(), lambda t, d: None, budget={"steps": 1}))


# ---------------------------------------------------------------- Planner


def test_build_plan_with_explicit_and_sequential_dependencies():
    plan = build_plan(
        "Ship the release",
        [
            {"id": "a", "title": "Build"},
            {"title": "Test"},
            {"title": "Deploy", "depends_on": ["a"]},
        ],
        sequential=True,
    )
    assert plan.ids == ["a", "step-2", "step-3"]
    assert plan.step("step-2").depends_on == ("a",)
    assert plan.step("step-3").depends_on == ("a",)
    assert plan.execution_order() == ["a", "step-2", "step-3"]
    assert plan.to_dict()["goal"] == "Ship the release"


def test_build_plan_without_sequential_has_no_implicit_dependencies():
    plan = build_plan("g", [{"title": "One"}, {"title": "Two"}])
    assert all(step.depends_on == () for step in plan.steps)


def test_build_plan_reports_every_problem_it_finds():
    with pytest.raises(PlanValidationError) as info:
        build_plan(
            "   ",
            [
                {"id": "x", "title": ""},
                {"id": "x", "title": "fine"},
                {"id": "x", "title": "duplicate id"},
                {"id": "bad id", "title": "t", "colour": "red"},
                "not an object",
                {"title": "t", "timeout": -1},
            ],
        )
    problems = info.value.problems
    assert any(p.startswith("goal:") for p in problems)
    assert any("steps[0].title" in p for p in problems)
    assert "steps[2].id: duplicate step id 'x'" in problems
    assert any("steps[3].id" in p for p in problems)
    assert any("steps[3].colour: unknown field" in p for p in problems)
    assert any("steps[4]: must be an object" in p for p in problems)
    assert any("steps[5].timeout" in p for p in problems)


def test_unknown_dependency_and_cycle_are_reported_with_field_names():
    with pytest.raises(PlanValidationError) as unknown:
        build_plan("g", [{"id": "a", "title": "A", "depends_on": ["ghost"]}])
    assert unknown.value.problems == ["steps[0].depends_on: unknown step 'ghost'"]

    with pytest.raises(PlanValidationError) as cyclic:
        build_plan(
            "g",
            [
                {"id": "a", "title": "A", "depends_on": ["b"]},
                {"id": "b", "title": "B", "depends_on": ["a"]},
            ],
        )
    assert "cycle" in cyclic.value.problems[0]


def test_field_level_validation_messages():
    with pytest.raises(PlanValidationError) as info:
        build_plan(
            "g",
            [
                {"title": "t", "max_retries": True},
                {"title": "t", "arguments": {"x": object()}},
                {"title": "t", "tool": "bad tool name"},
                {"title": "t", "required": "yes"},
                {"title": "t", "depends_on": "step-1"},
            ],
        )
    text = " | ".join(info.value.problems)
    assert "steps[0].max_retries" in text
    assert "steps[1].arguments: must contain only JSON-serializable values" in text
    assert "steps[2].tool" in text
    assert "steps[3].required" in text
    assert "steps[4].depends_on: must be a list of step ids" in text


def test_structural_problems_for_steps_list():
    with pytest.raises(PlanValidationError) as not_list:
        build_plan("g", "abc")
    assert not_list.value.problems == ["steps: must be a list of step objects"]
    with pytest.raises(PlanValidationError) as empty:
        build_plan("g", [])
    assert empty.value.problems == ["steps: at least one step is required"]
    with pytest.raises(PlanValidationError) as too_many:
        build_plan("g", [{"title": "a"}, {"title": "b"}, {"title": "c"}], max_steps=2)
    assert "exceeds the limit of 2" in too_many.value.problems[0]
    with pytest.raises(ValueError):
        build_plan("g", [{"title": "a"}], max_steps=0)


def test_plan_to_dag_carries_title_tool_and_arguments_into_payloads():
    plan = build_plan(
        "fetch things",
        [{"id": "f", "title": "Fetch", "tool": "web_search", "arguments": {"query": "x"}, "timeout": 2.5}],
    )
    task = plan.to_dag().get("f")
    assert task.payload == {"title": "Fetch", "tool": "web_search", "arguments": {"query": "x"}}
    assert task.timeout == 2.5
    assert task_title(task) == "Fetch"
    bare = DAG().add_task("bare")
    assert task_title(bare) == "bare"
    with pytest.raises(KeyError):
        plan.step("missing")


def test_decompose_splits_on_connectors_and_sentence_boundaries():
    specs = decompose_goal(
        "Download the dataset. Then clean the rows, and then train the model "
        "after that publish the metrics"
    )
    assert [spec["title"] for spec in specs] == [
        "Download the dataset",
        "Clean the rows",
        "Train the model",
        "Publish the metrics",
    ]
    assert "depends_on" not in specs[0]
    assert [spec["depends_on"] for spec in specs[1:]] == [["step-1"], ["step-2"], ["step-3"]]


def test_decompose_handles_semicolons_newlines_and_word_boundaries():
    specs = decompose_goal("Collect logs; summarize them\nFinally post the summary")
    assert [spec["title"] for spec in specs] == ["Collect logs", "Summarize them", "Post the summary"]
    single = decompose_goal("Use authenticated tokens")
    assert len(single) == 1
    assert single[0]["title"] == "Use authenticated tokens"


def test_decompose_rejects_bad_input():
    with pytest.raises(TypeError):
        decompose_goal(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        decompose_goal("   ")
    with pytest.raises(ValueError):
        decompose_goal("... ; !!")
    with pytest.raises(ValueError, match="more than max_steps"):
        decompose_goal("a task then b task then c task", max_steps=2)
    with pytest.raises(ValueError):
        decompose_goal("ok task", max_steps=0)
    with pytest.raises(ValueError):
        decompose_goal("x" * 5000)


def test_plan_from_goal_runs_end_to_end_in_stated_order():
    plan = plan_from_goal("Fetch data then clean it and then report results")
    order: list[str] = []

    async def handler(task, deps):
        order.append(task_title(task))
        return task.payload["title"].lower()

    report = asyncio.run(Executor().run(plan.to_dag(), handler))
    assert report.ok
    assert order == ["Fetch data", "Clean it", "Report results"]
    assert report.results()["step-3"] == "report results"


def test_blocked_by_accepts_one_shot_iterables():
    dag = _chain("a", "b", "c")
    assert dag.blocked_by(iter(["a"])) == {"b", "c"}
    assert dag.blocked_by(x for x in ["b"]) == {"c"}
