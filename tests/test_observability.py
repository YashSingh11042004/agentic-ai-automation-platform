"""Tests for backend/observability: events, metrics, tracing and cost accounting."""

import json
import math
import os
import sys
import threading
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from observability.cost import (  # noqa: E402
    BudgetExceededError,
    BudgetPolicy,
    CostError,
    CostLedger,
    ModelPrice,
    PriceTable,
    TokenUsage,
    UnknownModelError,
    estimate_cost,
)
from observability.events import (  # noqa: E402
    SCHEMA_VERSION,
    ApprovalDecided,
    ApprovalRequested,
    ErrorEvent,
    EventValidationError,
    RunFinished,
    RunStarted,
    StepEvent,
    StepState,
    ToolCallEvent,
    append_events,
    decode_event,
    dumps_event_lines,
    encode_event,
    event_to_dict,
    loads_event_lines,
    read_events,
    summarize_events,
)
from observability.metrics import (  # noqa: E402
    Counter,
    Histogram,
    MetricError,
    MetricsRegistry,
    estimate_quantile,
    percentile,
)
from observability.tracing import (  # noqa: E402
    STATUS_ERROR,
    STATUS_OK,
    Span,
    SpanStateError,
    Tracer,
    current_span,
)

UTC = timezone.utc


def _sample_events(run_id: str = "run-1"):
    return [
        RunStarted(run_id=run_id, goal="book a flight", workflow_name="travel", model="m1"),
        StepEvent(run_id=run_id, step_index=0, state=StepState.running, tool_name="search"),
        ToolCallEvent(
            run_id=run_id,
            call_id="c1",
            tool_name="search",
            arguments={"query": "flights", "max": 3},
            succeeded=True,
            duration_ms=12.5,
            result_summary="3 results",
        ),
        ApprovalRequested(run_id=run_id, approval_id="a1", tool_name="book", reason="spends money"),
        ApprovalDecided(run_id=run_id, approval_id="a1", tool_name="book", approved=True, decided_by="ops"),
        ErrorEvent(run_id=run_id, code="rate_limited", message="slow down", recoverable=True),
        StepEvent(run_id=run_id, step_index=1, state=StepState.completed, tool_name="book"),
        RunFinished(run_id=run_id, status="completed", duration_ms=840.0, total_steps=2),
    ]


# ---------------------------------------------------------------------------
# events
# ---------------------------------------------------------------------------


def test_run_started_round_trip_keeps_all_fields():
    event = RunStarted(run_id="run-1", goal="summarise the report", workflow_name="docs", model="x")
    decoded = decode_event(encode_event(event))
    assert isinstance(decoded, RunStarted)
    assert decoded == event


def test_every_event_type_round_trips_through_json_lines():
    events = _sample_events()
    text = dumps_event_lines(events)
    assert text.count("\n") == len(events)
    restored = loads_event_lines(text)
    assert [type(item) for item in restored] == [type(item) for item in events]
    assert restored == events


def test_encoded_event_carries_version_type_and_utc_timestamp():
    payload = json.loads(encode_event(RunStarted(run_id="r", goal="g")))
    assert payload["schema_version"] == SCHEMA_VERSION == 1
    assert payload["event_type"] == "run_started"
    assert payload["run_id"] == "r"
    parsed = datetime.fromisoformat(payload["timestamp"].replace("Z", "+00:00"))
    assert parsed.utcoffset() == timedelta(0)


def test_default_timestamp_is_timezone_aware():
    event = RunStarted(run_id="r", goal="g")
    assert event.timestamp.tzinfo is not None
    assert event.timestamp.utcoffset() == timedelta(0)


def test_aware_timestamp_is_normalised_to_utc():
    offset = timezone(timedelta(hours=5, minutes=30))
    stamp = datetime(2026, 1, 2, 12, 0, tzinfo=offset)
    event = RunStarted(run_id="r", goal="g", timestamp=stamp)
    assert event.timestamp.utcoffset() == timedelta(0)
    assert event.timestamp == stamp


def test_naive_timestamp_is_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        RunStarted(run_id="r", goal="g", timestamp=datetime(2026, 1, 1, 0, 0))


def test_unsupported_schema_version_is_rejected_on_decode():
    payload = event_to_dict(RunStarted(run_id="r", goal="g"))
    payload["schema_version"] = 2
    with pytest.raises(EventValidationError, match="unsupported schema_version 2"):
        decode_event(payload)


def test_missing_schema_version_is_rejected_on_decode():
    payload = event_to_dict(RunStarted(run_id="r", goal="g"))
    del payload["schema_version"]
    with pytest.raises(EventValidationError, match="missing required field.*schema_version"):
        decode_event(payload)


def test_unknown_event_type_lists_valid_types():
    payload = event_to_dict(RunStarted(run_id="r", goal="g"))
    payload["event_type"] = "teleport"
    with pytest.raises(EventValidationError, match="unknown event_type 'teleport'.*tool_call"):
        decode_event(payload)


def test_extra_fields_are_rejected_to_catch_typos():
    payload = event_to_dict(RunStarted(run_id="r", goal="g"))
    payload["goall"] = "typo"
    with pytest.raises(EventValidationError, match="goall"):
        decode_event(payload)


@pytest.mark.parametrize("bad_run_id", ["", "has space", "x" * 129, "slash/inside"])
def test_invalid_run_ids_are_rejected(bad_run_id):
    with pytest.raises(ValueError, match="run_id"):
        RunStarted(run_id=bad_run_id, goal="g")


def test_run_id_with_allowed_punctuation_is_accepted():
    assert RunStarted(run_id="team.a:run_42-x", goal="g").run_id == "team.a:run_42-x"


def test_error_only_allowed_when_run_failed():
    with pytest.raises(ValueError, match="only be set when status is 'failed'"):
        RunFinished(run_id="r", status="completed", duration_ms=1.0, error="boom")
    failed = RunFinished(run_id="r", status="failed", duration_ms=1.0, error="boom")
    assert failed.error == "boom"


def test_negative_or_non_finite_durations_are_rejected():
    with pytest.raises(ValueError):
        RunFinished(run_id="r", status="completed", duration_ms=-1.0)
    with pytest.raises(ValueError):
        RunFinished(run_id="r", status="completed", duration_ms=math.nan)
    with pytest.raises(ValueError):
        ToolCallEvent(run_id="r", call_id="c", tool_name="t", duration_ms=math.inf)


def test_error_code_must_be_snake_case():
    with pytest.raises(ValueError):
        ErrorEvent(run_id="r", code="Rate-Limited", message="nope")
    assert ErrorEvent(run_id="r", code="rate_limited", message="ok").recoverable is False


def test_step_state_must_be_a_known_value():
    payload = event_to_dict(StepEvent(run_id="r", step_index=0, state=StepState.running))
    payload["state"] = "exploded"
    with pytest.raises(EventValidationError, match="state"):
        decode_event(payload)


def test_invalid_json_reports_position():
    with pytest.raises(EventValidationError, match="line 1, column"):
        decode_event("{not json")


def test_non_object_json_is_rejected():
    with pytest.raises(EventValidationError, match="JSON object"):
        decode_event("[1, 2, 3]")


def test_unsupported_payload_type_is_rejected():
    with pytest.raises(EventValidationError, match="expected str, bytes or mapping"):
        decode_event(12345)  # type: ignore[arg-type]


def test_bytes_payload_is_accepted():
    raw = encode_event(RunStarted(run_id="r", goal="g")).encode("utf-8")
    assert isinstance(decode_event(raw), RunStarted)


def test_loads_event_lines_reports_the_failing_line_number():
    good = encode_event(RunStarted(run_id="r", goal="g"))
    text = f"{good}\n\n{good}\n{{broken\n"
    with pytest.raises(EventValidationError, match="line 4"):
        loads_event_lines(text)


def test_loads_event_lines_skips_blank_lines():
    good = encode_event(RunStarted(run_id="r", goal="g"))
    assert len(loads_event_lines(f"\n{good}\n   \n{good}")) == 2


def test_non_serializable_tool_arguments_raise_validation_error():
    event = ToolCallEvent(run_id="r", call_id="c", tool_name="t", arguments={"blob": object()})
    with pytest.raises(EventValidationError, match="cannot serialize ToolCallEvent"):
        encode_event(event)


def test_encode_rejects_objects_that_are_not_events():
    with pytest.raises(EventValidationError, match="not an agent event"):
        encode_event({"event_type": "run_started"})  # type: ignore[arg-type]


def test_append_and_read_events_round_trip(tmp_path):
    log = tmp_path / "logs" / "runs.jsonl"
    assert append_events(log, _sample_events("run-a")) == 8
    assert append_events(log, _sample_events("run-b")[:2]) == 2
    assert append_events(log, []) == 0
    events = read_events(log)
    assert len(events) == 10
    assert {event.run_id for event in events} == {"run-a", "run-b"}


def test_read_events_reports_missing_file(tmp_path):
    with pytest.raises(EventValidationError, match="not found"):
        read_events(tmp_path / "absent.jsonl")


def test_summarize_events_counts_tools_approvals_and_statuses():
    events = _sample_events("run-a") + [
        RunStarted(run_id="run-b", goal="second"),
        ToolCallEvent(run_id="run-b", call_id="x", tool_name="search", succeeded=False),
        ApprovalDecided(run_id="run-b", approval_id="a2", tool_name="book", approved=False),
        ErrorEvent(run_id="run-b", code="fatal", message="dead", recoverable=False),
        RunFinished(run_id="run-b", status="failed", duration_ms=5.0, error="dead"),
    ]
    summary = summarize_events(events)
    assert summary.run_ids == {"run-a", "run-b"}
    assert summary.tool_calls == 2
    assert summary.failed_tool_calls == 1
    assert summary.tool_usage == {"search": 2}
    assert summary.approvals_requested == 1
    assert summary.approvals_granted == 1
    assert summary.approvals_rejected == 1
    assert summary.errors == 2
    assert summary.unrecoverable_errors == 1
    assert summary.statuses == {"run-a": "completed", "run-b": "failed"}
    assert summary.event_counts["tool_call"] == 2
    assert summary.succeeded is False


def test_run_without_finish_event_is_not_guessed():
    summary = summarize_events([RunStarted(run_id="open", goal="still going")])
    assert summary.statuses == {}
    assert summary.succeeded is False
    assert summary.run_ids == {"open"}


def test_summary_reports_success_only_when_every_run_completed():
    events = [
        RunStarted(run_id="a", goal="g"),
        RunFinished(run_id="a", status="completed", duration_ms=1.0),
        RunStarted(run_id="b", goal="g"),
        RunFinished(run_id="b", status="completed", duration_ms=2.0),
    ]
    assert summarize_events(events).succeeded is True


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def test_counter_increments_per_label_set():
    registry = MetricsRegistry()
    counter = registry.counter("http_requests_total", "Requests", labels=["method"])
    counter.inc(labels={"method": "GET"})
    counter.inc(2, {"method": "GET"})
    counter.inc(labels={"method": "POST"})
    assert counter.value({"method": "GET"}) == 3
    assert counter.value({"method": "POST"}) == 1
    assert counter.value({"method": "DELETE"}) == 0
    assert counter.series_count() == 2


def test_counter_rejects_negative_and_non_finite_amounts():
    counter = MetricsRegistry().counter("c_total")
    with pytest.raises(MetricError, match="cannot decrease"):
        counter.inc(-1)
    with pytest.raises(MetricError, match="finite"):
        counter.inc(math.nan)
    with pytest.raises(MetricError, match="number"):
        counter.inc(True)


def test_label_keys_must_match_exactly():
    counter = MetricsRegistry().counter("requests_total", labels=["method", "route"])
    with pytest.raises(MetricError, match="missing=\\['route'\\]"):
        counter.inc(labels={"method": "GET"})
    with pytest.raises(MetricError, match="unexpected=\\['status'\\]"):
        counter.inc(labels={"method": "GET", "route": "/", "status": "200"})
    with pytest.raises(MetricError):
        counter.inc()


def test_label_values_are_coerced_to_strings():
    counter = MetricsRegistry().counter("codes_total", labels=["code"])
    counter.inc(labels={"code": 404})
    assert counter.value({"code": "404"}) == 1


@pytest.mark.parametrize("bad_name", ["1starts_with_digit", "has-dash", "", "sp ace"])
def test_invalid_metric_names_are_rejected(bad_name):
    with pytest.raises(MetricError, match="invalid metric name"):
        MetricsRegistry().counter(bad_name)


@pytest.mark.parametrize("bad_label", ["__reserved", "has-dash", "1abc"])
def test_invalid_label_names_are_rejected(bad_label):
    with pytest.raises(MetricError, match="invalid label name"):
        MetricsRegistry().counter("ok_total", labels=[bad_label])


def test_duplicate_label_names_are_rejected():
    with pytest.raises(MetricError, match="duplicate label"):
        MetricsRegistry().gauge("g", labels=["a", "a"])


def test_le_label_is_reserved_for_histograms():
    with pytest.raises(MetricError, match="reserved"):
        MetricsRegistry().histogram("h_seconds", labels=["le"])


def test_registry_returns_the_same_object_for_matching_registration():
    registry = MetricsRegistry()
    first = registry.counter("jobs_total", "Jobs", labels=["queue"])
    second = registry.counter("jobs_total", "Different help text", labels=["queue"])
    assert first is second
    assert "jobs_total" in registry
    assert registry.names() == ["jobs_total"]
    assert len(registry) == 1


def test_registry_rejects_conflicting_kind_or_labels():
    registry = MetricsRegistry()
    registry.counter("shared_total")
    with pytest.raises(MetricError, match="already registered"):
        registry.gauge("shared_total")
    registry.gauge("depth", labels=["queue"])
    with pytest.raises(MetricError, match="already registered"):
        registry.gauge("depth", labels=["other"])


def test_histogram_registration_must_match_buckets():
    registry = MetricsRegistry()
    registry.histogram("lat_seconds", buckets=[0.1, 1.0])
    with pytest.raises(MetricError):
        registry.histogram("lat_seconds", buckets=[0.1, 2.0])


def test_registry_get_unknown_metric_raises_key_error():
    with pytest.raises(KeyError):
        MetricsRegistry().get("nope")


def test_gauge_set_inc_and_dec():
    gauge = MetricsRegistry().gauge("queue_depth", labels=["queue"])
    gauge.set(5, {"queue": "default"})
    gauge.inc(2, {"queue": "default"})
    gauge.dec(labels={"queue": "default"})
    assert gauge.value({"queue": "default"}) == 6
    gauge.set(-3, {"queue": "default"})
    assert gauge.value({"queue": "default"}) == -3


def test_gauge_rejects_non_finite_values():
    gauge = MetricsRegistry().gauge("g")
    with pytest.raises(MetricError):
        gauge.set(math.inf)


def test_histogram_buckets_are_cumulative_and_upper_inclusive():
    histogram = MetricsRegistry().histogram("latency_seconds", buckets=[0.1, 0.5, 1.0])
    for value in (0.05, 0.1, 0.3, 0.9, 4.0):
        histogram.observe(value)
    assert histogram.bucket_counts() == {0.1: 2, 0.5: 3, 1.0: 4}
    assert histogram.count() == 5
    assert histogram.sum() == pytest.approx(5.35)


@pytest.mark.parametrize(
    "buckets, message",
    [
        ([], "at least one bucket"),
        ([1.0, 0.5], "strictly increasing"),
        ([0.5, 0.5], "strictly increasing"),
        ([math.inf], "finite"),
    ],
)
def test_invalid_histogram_buckets_are_rejected(buckets, message):
    with pytest.raises(MetricError, match=message):
        MetricsRegistry().histogram("h_seconds", buckets=buckets)


def test_histogram_sample_window_must_be_positive():
    with pytest.raises(MetricError, match="sample_window"):
        MetricsRegistry().histogram("h_seconds", sample_window=0)


def test_histogram_time_context_manager_records_one_observation():
    histogram = MetricsRegistry().histogram("op_seconds", labels=["op"])
    with histogram.time({"op": "fetch"}):
        pass
    assert histogram.count({"op": "fetch"}) == 1
    assert 0 <= histogram.sum({"op": "fetch"}) < 5


def test_histogram_observation_inside_time_block_is_recorded_even_on_error():
    histogram = MetricsRegistry().histogram("op_seconds")
    with pytest.raises(RuntimeError):
        with histogram.time():
            raise RuntimeError("boom")
    assert histogram.count() == 1


def test_percentile_uses_linear_interpolation():
    values = [1, 2, 3, 4]
    assert percentile(values, 0) == 1
    assert percentile(values, 50) == pytest.approx(2.5)
    assert percentile(values, 25) == pytest.approx(1.75)
    assert percentile(values, 100) == 4
    assert percentile([7.0], 99) == 7.0
    assert percentile([9, 1, 5], 50) == 5.0


def test_percentile_rejects_empty_input_and_bad_quantiles():
    with pytest.raises(MetricError, match="empty"):
        percentile([], 50)
    with pytest.raises(MetricError, match="between 0 and 100"):
        percentile([1, 2], 101)
    with pytest.raises(MetricError):
        percentile([1, 2], math.nan)


def test_histogram_percentile_is_none_without_samples():
    histogram = MetricsRegistry().histogram("h_seconds")
    assert histogram.percentile(50) is None
    assert histogram.estimated_quantile(0.5) is None


def test_histogram_percentile_only_uses_the_recent_window():
    histogram = MetricsRegistry().histogram("h_seconds", sample_window=3)
    for value in (100.0, 1.0, 2.0, 3.0):
        histogram.observe(value)
    assert histogram.count() == 4
    assert histogram.percentile(100) == 3.0
    assert histogram.percentile(0) == 1.0


def test_estimated_quantile_interpolates_inside_bucket():
    bounds = [1.0, 2.0, 5.0]
    cumulative = [2, 4, 4]
    assert estimate_quantile(bounds, cumulative, 4, 0.5) == pytest.approx(1.0)
    assert estimate_quantile(bounds, cumulative, 4, 0.75) == pytest.approx(1.5)
    assert estimate_quantile(bounds, cumulative, 4, 1.0) == pytest.approx(2.0)


def test_estimated_quantile_in_inf_bucket_returns_highest_finite_bound():
    histogram = MetricsRegistry().histogram("h_seconds", buckets=[1.0, 5.0])
    histogram.observe(0.5)
    histogram.observe(100.0)
    assert histogram.estimated_quantile(0.99) == 5.0


def test_estimated_quantile_rejects_out_of_range_quantile():
    with pytest.raises(MetricError):
        estimate_quantile([1.0], [1], 1, 1.5)


def test_prometheus_output_matches_text_exposition_format():
    registry = MetricsRegistry()
    requests = registry.counter("http_requests_total", "Total HTTP requests", labels=["method"])
    requests.inc(3, {"method": "GET"})
    depth = registry.gauge("queue_depth", "Jobs waiting")
    depth.set(2.5)
    latency = registry.histogram("latency_seconds", "Request latency", buckets=[0.1, 1.0])
    latency.observe(0.0625)
    latency.observe(0.5)
    expected = "\n".join(
        [
            "# HELP http_requests_total Total HTTP requests",
            "# TYPE http_requests_total counter",
            'http_requests_total{method="GET"} 3',
            "# HELP latency_seconds Request latency",
            "# TYPE latency_seconds histogram",
            'latency_seconds_bucket{le="0.1"} 1',
            'latency_seconds_bucket{le="1"} 2',
            'latency_seconds_bucket{le="+Inf"} 2',
            "latency_seconds_sum 0.5625",
            "latency_seconds_count 2",
            "# HELP queue_depth Jobs waiting",
            "# TYPE queue_depth gauge",
            "queue_depth 2.5",
            "",
        ]
    )
    assert registry.render_prometheus() == expected


def test_unlabeled_metrics_render_zero_before_first_observation():
    registry = MetricsRegistry()
    registry.counter("errors_total", "Errors")
    registry.histogram("empty_seconds", "Empty", buckets=[1.0])
    text = registry.render_prometheus()
    assert "errors_total 0" in text
    assert 'empty_seconds_bucket{le="1"} 0' in text
    assert "empty_seconds_count 0" in text


def test_labelled_metric_with_no_series_renders_only_metadata():
    registry = MetricsRegistry()
    registry.counter("unused_total", "Unused", labels=["kind"])
    text = registry.render_prometheus()
    assert "# TYPE unused_total counter" in text
    assert "unused_total{" not in text
    assert "unused_total 0" not in text


def test_label_values_are_escaped_in_exposition():
    registry = MetricsRegistry()
    counter = registry.counter("events_total", "Help with \\ and\nnewline", labels=["msg"])
    counter.inc(labels={"msg": 'say "hi"\\now\nplease'})
    text = registry.render_prometheus()
    assert '# HELP events_total Help with \\\\ and\\nnewline' in text
    assert 'events_total{msg="say \\"hi\\"\\\\now\\nplease"} 1' in text


def test_histogram_exposition_contains_one_bucket_series_per_label_set():
    registry = MetricsRegistry()
    histogram = registry.histogram("dur_seconds", labels=["route"], buckets=[1.0])
    histogram.observe(0.5, {"route": "/a"})
    histogram.observe(2.0, {"route": "/b"})
    text = registry.render_prometheus()
    assert 'dur_seconds_bucket{route="/a",le="1"} 1' in text
    assert 'dur_seconds_bucket{route="/a",le="+Inf"} 1' in text
    assert 'dur_seconds_bucket{route="/b",le="1"} 0' in text
    assert 'dur_seconds_count{route="/b"} 1' in text


def test_empty_registry_renders_empty_string():
    assert MetricsRegistry().render_prometheus() == ""


def test_snapshot_lists_counters_and_gauges_but_not_histograms():
    registry = MetricsRegistry()
    registry.counter("a_total").inc(4)
    registry.gauge("b", labels=["x"]).set(1, {"x": "y"})
    registry.histogram("c_seconds").observe(1.0)
    snapshot = registry.snapshot()
    assert set(snapshot) == {"a_total", "b"}
    assert snapshot["a_total"] == {"type": "counter", "series": [{"labels": {}, "value": 4.0}]}
    assert snapshot["b"]["series"] == [{"labels": {"x": "y"}, "value": 1.0}]


def test_metrics_registry_get_returns_registered_object():
    registry = MetricsRegistry()
    counter = registry.counter("x_total")
    assert registry.get("x_total") is counter
    assert isinstance(registry.get("x_total"), Counter)
    assert isinstance(registry.histogram("y_seconds"), Histogram)


def test_counter_is_thread_safe_under_concurrent_increments():
    counter = MetricsRegistry().counter("parallel_total", labels=["worker"])

    def work():
        for _ in range(1000):
            counter.inc(labels={"worker": "w"})

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert counter.value({"worker": "w"}) == 8000


# ---------------------------------------------------------------------------
# tracing
# ---------------------------------------------------------------------------


def test_nested_spans_record_parent_and_share_trace_id():
    tracer = Tracer(service_name="test-service")
    with tracer.start_span("run") as root:
        assert current_span() is root
        with tracer.start_span("step") as step:
            assert current_span() is step
            with tracer.start_span("tool") as tool:
                pass
        assert current_span() is root
    assert current_span() is None
    assert step.parent_span_id == root.span_id
    assert tool.parent_span_id == step.span_id
    assert root.parent_span_id is None
    assert {root.trace_id, step.trace_id, tool.trace_id} == {root.trace_id}
    assert [span.name for span in tracer.finished_spans()] == ["tool", "step", "run"]


def test_explicit_parent_overrides_active_span():
    tracer = Tracer()
    other = tracer.start_span("other")
    with tracer.start_span("active"):
        child = tracer.start_span("child", parent=other)
        child.end()
    other.end()
    assert child.parent_span_id == other.span_id
    assert child.trace_id == other.trace_id


def test_separate_roots_get_separate_trace_ids():
    tracer = Tracer()
    first = tracer.start_span("a")
    second = tracer.start_span("b")
    assert first.trace_id != second.trace_id
    first.end()
    second.end()


def test_span_context_is_isolated_per_thread():
    tracer = Tracer()
    seen = {}

    def worker(label):
        with tracer.start_span(label) as span:
            seen[label] = span.parent_span_id

    with tracer.start_span("main-thread"):
        threads = [threading.Thread(target=worker, args=(name,)) for name in ("t1", "t2")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert seen == {"t1": None, "t2": None}


def test_durations_are_non_negative_and_none_while_open():
    tracer = Tracer()
    span = tracer.start_span("timed")
    assert span.duration_ms is None
    assert span.is_finished is False
    span.end()
    assert span.is_finished is True
    assert span.duration_ms >= 0


def test_ending_a_span_twice_is_a_noop():
    tracer = Tracer()
    span = tracer.start_span("once")
    span.end()
    first_duration = span.duration_ms
    span.end(error=RuntimeError("late"))
    assert span.duration_ms == first_duration
    assert span.status == STATUS_OK
    assert len(tracer.finished_spans()) == 1


def test_exception_inside_span_is_recorded_and_propagates():
    tracer = Tracer()
    with pytest.raises(ValueError, match="bad input"):
        with tracer.start_span("parse") as span:
            raise ValueError("bad input")
    assert span.status == STATUS_ERROR
    assert span.error_type == "ValueError"
    assert span.error_message == "bad input"
    assert span.is_finished
    assert current_span() is None


def test_error_in_child_does_not_mark_parent_when_caught():
    tracer = Tracer()
    with tracer.start_span("parent") as parent:
        with pytest.raises(KeyError):
            with tracer.start_span("child") as child:
                raise KeyError("missing")
    assert child.status == STATUS_ERROR
    assert parent.status == STATUS_OK


def test_record_exception_adds_event_and_error_fields():
    tracer = Tracer()
    span = tracer.start_span("risky")
    span.record_exception(ConnectionError("refused"))
    span.end()
    assert span.status == STATUS_ERROR
    assert span.error_type == "ConnectionError"
    assert span.events[0]["name"] == "exception"
    assert span.events[0]["attributes"] == {"type": "ConnectionError", "message": "refused"}


def test_set_error_marks_span_without_exception():
    tracer = Tracer()
    span = tracer.start_span("validate")
    span.set_error("schema mismatch", error_type="ValidationError")
    span.end()
    payload = span.to_dict()
    assert payload["status"] == "error"
    assert payload["error_type"] == "ValidationError"
    assert payload["error_message"] == "schema mismatch"


def test_attributes_are_validated_and_stored():
    tracer = Tracer()
    span = tracer.start_span("attrs", attributes={"model": "m1", "retries": 2})
    span.set_attribute("ok", True)
    span.set_attributes({"tags": ["a", "b"], "ratio": 0.5, "none": None})
    span.end()
    assert span.attributes == {
        "model": "m1",
        "retries": 2,
        "ok": True,
        "tags": ["a", "b"],
        "ratio": 0.5,
        "none": None,
    }


@pytest.mark.parametrize("bad_value", [{"nested": 1}, object(), math.nan, [1, {"x": 2}]])
def test_invalid_attribute_values_are_rejected(bad_value):
    span = Tracer().start_span("bad")
    with pytest.raises(TypeError):
        span.set_attribute("key", bad_value)
    span.end()


def test_empty_attribute_key_is_rejected():
    span = Tracer().start_span("bad")
    with pytest.raises(TypeError, match="keys"):
        span.set_attribute("  ", 1)
    span.end()


def test_set_attributes_is_all_or_nothing():
    span = Tracer().start_span("atomic")
    with pytest.raises(TypeError):
        span.set_attributes({"good": 1, "bad": {"no": "dicts"}})
    assert span.attributes == {}
    span.end()


def test_modifying_an_ended_span_raises():
    tracer = Tracer()
    span = tracer.start_span("closed")
    span.end()
    with pytest.raises(SpanStateError):
        span.set_attribute("late", 1)
    with pytest.raises(SpanStateError):
        span.add_event("late")
    with pytest.raises(SpanStateError):
        span.set_error("late")


def test_child_cannot_start_under_finished_parent():
    tracer = Tracer()
    parent = tracer.start_span("parent")
    parent.end()
    with pytest.raises(SpanStateError, match="finished span"):
        tracer.start_span("orphan", parent=parent)


def test_span_events_record_offsets_and_attributes():
    span = Tracer().start_span("evented")
    span.add_event("cache_miss", {"key": "abc"})
    span.end()
    event = span.events[0]
    assert event["name"] == "cache_miss"
    assert event["attributes"] == {"key": "abc"}
    assert event["offset_ms"] >= 0


def test_children_of_and_trace_queries():
    tracer = Tracer()
    with tracer.start_span("root") as root:
        with tracer.start_span("first"):
            pass
        with tracer.start_span("second"):
            pass
    children = tracer.children_of(root)
    assert [child.name for child in children] == ["first", "second"]
    assert len(tracer.trace(root.trace_id)) == 3
    assert tracer.trace("does-not-exist") == []


def test_to_jsonl_emits_one_json_object_per_finished_span():
    tracer = Tracer(service_name="svc")
    with tracer.start_span("parent") as parent:
        with tracer.start_span("child", attributes={"tool": "search"}):
            pass
    lines = tracer.to_jsonl().splitlines()
    assert len(lines) == 2
    records = [json.loads(line) for line in lines]
    child = next(record for record in records if record["name"] == "child")
    assert child["parent_span_id"] == parent.span_id
    assert child["attributes"] == {"tool": "search"}
    assert child["service"] == "svc"
    assert child["status"] == "ok"
    assert child["duration_ms"] >= 0
    assert child["start_time"].endswith("+00:00")


def test_export_jsonl_writes_file_and_supports_append(tmp_path):
    tracer = Tracer()
    with tracer.start_span("one"):
        pass
    target = tmp_path / "traces" / "spans.jsonl"
    assert tracer.export_jsonl(target) == 1
    assert tracer.export_jsonl(target, append=True) == 1
    assert len(target.read_text(encoding="utf-8").splitlines()) == 2
    assert tracer.export_jsonl(target) == 1
    assert len(target.read_text(encoding="utf-8").splitlines()) == 1


def test_bounded_buffer_drops_oldest_spans_and_counts_them():
    tracer = Tracer(max_finished=2)
    for name in ("a", "b", "c", "d"):
        with tracer.start_span(name):
            pass
    assert [span.name for span in tracer.finished_spans()] == ["c", "d"]
    assert tracer.dropped_spans == 2
    tracer.clear()
    assert tracer.finished_spans() == []
    assert tracer.dropped_spans == 0


@pytest.mark.parametrize("kwargs", [{"service_name": ""}, {"max_finished": 0}, {"max_finished": True}])
def test_tracer_configuration_is_validated(kwargs):
    with pytest.raises(ValueError):
        Tracer(**kwargs)


def test_blank_span_names_are_rejected():
    with pytest.raises(ValueError):
        Tracer().start_span("   ")


def test_span_class_is_exposed_for_type_checks():
    assert isinstance(Tracer().start_span("typed"), Span)


# ---------------------------------------------------------------------------
# cost
# ---------------------------------------------------------------------------

PRICES = {
    "models": {
        "alpha": {"input_per_mtok": 3, "output_per_mtok": 15},
        "beta": {
            "input_per_mtok": "1.0",
            "output_per_mtok": "5.0",
            "cache_read_per_mtok": "0.1",
            "cache_write_per_mtok": 1.25,
        },
    }
}


def _table():
    return PriceTable.from_dict(PRICES)


def test_estimate_cost_applies_per_million_rates():
    usage = TokenUsage(input_tokens=1_000_000, output_tokens=500_000)
    breakdown = estimate_cost("alpha", usage, _table())
    assert breakdown.input_usd == Decimal("3")
    assert breakdown.output_usd == Decimal("7.5")
    assert breakdown.total_usd == Decimal("10.5")


def test_cache_tokens_default_to_input_rate_when_not_priced():
    usage = TokenUsage(cache_read_tokens=2_000_000, cache_write_tokens=1_000_000)
    breakdown = estimate_cost("alpha", usage, _table())
    assert breakdown.cache_read_usd == Decimal("6")
    assert breakdown.cache_write_usd == Decimal("3")


def test_explicit_cache_rates_are_used():
    usage = TokenUsage(cache_read_tokens=1_000_000, cache_write_tokens=1_000_000)
    breakdown = estimate_cost("beta", usage, _table())
    assert breakdown.cache_read_usd == Decimal("0.1")
    assert breakdown.cache_write_usd == Decimal("1.25")


def test_small_charges_sum_without_float_drift():
    table = PriceTable([ModelPrice("tiny", Decimal("0.1"), Decimal("0"))])
    ledger = CostLedger(table)
    for _ in range(3):
        ledger.record("run", "tiny", TokenUsage(input_tokens=1))
    assert ledger.run_total("run") == Decimal("0.0000003")


def test_zero_usage_costs_nothing():
    breakdown = estimate_cost("alpha", TokenUsage(), _table())
    assert breakdown.total_usd == Decimal(0)


def test_unknown_model_error_lists_known_models():
    with pytest.raises(UnknownModelError, match="alpha, beta"):
        estimate_cost("gamma", TokenUsage(), _table())


def test_cost_breakdown_as_dict_uses_fixed_six_decimal_strings():
    breakdown = estimate_cost("beta", TokenUsage(input_tokens=1), _table())
    data = breakdown.as_dict()
    assert data["model"] == "beta"
    assert data["input_usd"] == "0.000001"
    assert data["total_usd"] == "0.000001"
    assert data["output_usd"] == "0.000000"


@pytest.mark.parametrize(
    "kwargs",
    [{"input_tokens": -1}, {"output_tokens": 1.5}, {"cache_read_tokens": True}],
)
def test_token_usage_rejects_invalid_counts(kwargs):
    with pytest.raises(CostError):
        TokenUsage(**kwargs)


def test_token_usage_addition_and_total():
    total = TokenUsage(1, 2, 3, 4) + TokenUsage(10, 20, 30, 40)
    assert total == TokenUsage(11, 22, 33, 44)
    assert total.total_tokens == 110
    with pytest.raises(TypeError):
        TokenUsage() + 5


def test_token_usage_from_mapping_rejects_unknown_keys():
    assert TokenUsage.from_mapping({"input_tokens": 4}) == TokenUsage(input_tokens=4)
    with pytest.raises(CostError, match="unknown token usage field"):
        TokenUsage.from_mapping({"input_token": 4})


@pytest.mark.parametrize(
    "entry, message",
    [
        ({"input_per_mtok": -1, "output_per_mtok": 1}, "must not be negative"),
        ({"input_per_mtok": "abc", "output_per_mtok": 1}, "not a valid number"),
        ({"input_per_mtok": True, "output_per_mtok": 1}, "not a boolean"),
        ({"input_per_mtok": math.inf, "output_per_mtok": 1}, "finite"),
        ({"input_per_mtok": 1, "output_per_mtok": 1, "surprise": 2}, "unknown price field"),
        ({"input_per_mtok": 1}, "missing: output_per_mtok"),
    ],
)
def test_price_entries_are_validated(entry, message):
    with pytest.raises(CostError, match=message):
        PriceTable.from_dict({"models": {"m": entry}})


def test_price_table_top_level_shape_is_validated():
    with pytest.raises(CostError, match='exactly one key'):
        PriceTable.from_dict({"models": {}, "currency": "USD"})
    with pytest.raises(CostError, match="non-empty"):
        PriceTable.from_dict({"models": {}})
    with pytest.raises(CostError, match="must be an object"):
        PriceTable.from_dict({"models": {"m": [1, 2]}})


def test_duplicate_price_entries_are_rejected():
    table = PriceTable([ModelPrice("m", 1, 1)])
    with pytest.raises(CostError, match="duplicate"):
        table.add(ModelPrice("m", 2, 2))


def test_price_table_membership_and_listing():
    table = _table()
    assert "alpha" in table
    assert "gamma" not in table
    assert table.models() == ["alpha", "beta"]
    assert len(table) == 2


def test_price_table_loads_from_json_file(tmp_path):
    path = tmp_path / "prices.json"
    path.write_text(json.dumps(PRICES), encoding="utf-8")
    assert PriceTable.from_json_file(path).models() == ["alpha", "beta"]


def test_price_table_file_errors_are_reported(tmp_path):
    with pytest.raises(CostError, match="not found"):
        PriceTable.from_json_file(tmp_path / "missing.json")
    broken = tmp_path / "broken.json"
    broken.write_text("{oops", encoding="utf-8")
    with pytest.raises(CostError, match="not valid JSON"):
        PriceTable.from_json_file(broken)


def test_model_name_must_be_non_empty():
    with pytest.raises(CostError, match="model name"):
        ModelPrice("  ", 1, 1)


def test_budget_policy_rejects_negative_limits():
    with pytest.raises(CostError, match="must not be negative"):
        BudgetPolicy(max_usd_per_run=Decimal("-1"))


def test_ledger_accumulates_per_run_and_per_model():
    ledger = CostLedger(_table())
    ledger.record("run-1", "alpha", TokenUsage(input_tokens=1_000_000))
    ledger.record("run-1", "beta", TokenUsage(output_tokens=1_000_000))
    ledger.record("run-2", "alpha", TokenUsage(output_tokens=100_000))
    record = ledger.run_cost("run-1")
    assert record is not None
    assert record.calls == 2
    assert record.usage == TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert record.cost_usd == Decimal("3") + Decimal("5")
    assert record.by_model == {"alpha": Decimal("3"), "beta": Decimal("5")}
    assert ledger.run_total("run-2") == Decimal("1.5")
    assert ledger.run_total("unknown") == Decimal(0)
    assert ledger.run_cost("unknown") is None
    assert ledger.runs() == ["run-1", "run-2"]
    assert ledger.grand_total() == Decimal("9.5")


def test_run_cost_returns_a_copy():
    ledger = CostLedger(_table())
    ledger.record("r", "alpha", TokenUsage(input_tokens=1))
    snapshot = ledger.run_cost("r")
    snapshot.by_model["alpha"] = Decimal(999)
    assert ledger.run_cost("r").by_model["alpha"] != Decimal(999)


def test_ledger_rejects_empty_run_id():
    with pytest.raises(CostError, match="run_id"):
        CostLedger(_table()).record("", "alpha", TokenUsage())


def test_budget_equal_to_limit_is_not_exceeded():
    ledger = CostLedger(_table(), BudgetPolicy(max_usd_per_run=Decimal("3")))
    ledger.record("r", "alpha", TokenUsage(input_tokens=1_000_000))
    status = ledger.check_budget("r")
    assert status.scope == "run"
    assert status.exceeded is False
    assert status.remaining_usd == Decimal(0)
    ledger.enforce("r")


def test_per_run_budget_exceeded_raises_on_enforce():
    ledger = CostLedger(_table(), BudgetPolicy(max_usd_per_run=Decimal("1")))
    ledger.record("r", "alpha", TokenUsage(input_tokens=1_000_000))
    status = ledger.check_budget("r")
    assert status.exceeded is True
    assert status.remaining_usd == Decimal(0)
    with pytest.raises(BudgetExceededError, match="run budget exceeded"):
        ledger.enforce("r")


def test_total_budget_is_checked_across_runs():
    ledger = CostLedger(_table(), BudgetPolicy(max_usd_total=Decimal("5")))
    ledger.record("a", "alpha", TokenUsage(input_tokens=1_000_000))
    ledger.record("b", "alpha", TokenUsage(input_tokens=1_000_000))
    status = ledger.check_budget("a")
    assert status.scope == "total"
    assert status.exceeded is True
    assert status.remaining_usd == Decimal(0)


def test_budget_without_limits_is_never_exceeded():
    ledger = CostLedger(_table())
    ledger.record("r", "alpha", TokenUsage(input_tokens=10**9))
    status = ledger.check_budget("r")
    assert status.exceeded is False
    assert status.remaining_usd is None
    ledger.enforce("r")


def test_can_afford_predicts_without_recording():
    ledger = CostLedger(_table(), BudgetPolicy(max_usd_per_run=Decimal("4")))
    assert ledger.can_afford("r", "alpha", TokenUsage(input_tokens=1_000_000)) is True
    assert ledger.can_afford("r", "alpha", TokenUsage(input_tokens=2_000_000)) is False
    assert ledger.run_total("r") == Decimal(0)


def test_can_afford_respects_total_budget():
    ledger = CostLedger(_table(), BudgetPolicy(max_usd_total=Decimal("2")))
    ledger.record("a", "beta", TokenUsage(input_tokens=1_000_000))
    assert ledger.can_afford("b", "beta", TokenUsage(input_tokens=500_000)) is True
    assert ledger.can_afford("b", "beta", TokenUsage(input_tokens=2_000_000)) is False
    assert ledger.policy.max_usd_total == Decimal("2")
