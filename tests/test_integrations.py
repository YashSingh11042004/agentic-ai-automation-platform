"""Tests for backend/integrations: webhooks, cron scheduling and notification templates."""

import hashlib
import hmac
import json
import os
import sys
import threading
from datetime import datetime, timedelta, timezone

import httpx
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from integrations import webhooks as webhooks_module  # noqa: E402
from integrations.notifications import (  # noqa: E402
    SLACK_HEADER_LIMIT,
    SLACK_SECTION_LIMIT,
    MessageTemplate,
    NotificationTemplate,
    TemplateError,
    TemplateRegistry,
    escape_slack,
)
from integrations.scheduler import (  # noqa: E402
    CronError,
    CronExpression,
    JobScheduler,
    SchedulerError,
)
from integrations.webhooks import (  # noqa: E402
    DELIVERY_HEADER,
    EVENT_HEADER,
    MAX_PAYLOAD_BYTES,
    SIGNATURE_HEADER,
    WebhookError,
    WebhookSender,
    build_payload,
    sign_body,
    verify_signature,
)

SECRET = "shared-secret-value"


def _cron(text):
    return CronExpression.parse(text)


# ---------------------------------------------------------------------------
# webhooks: payloads and signatures
# ---------------------------------------------------------------------------


def test_payload_is_canonical_json_with_envelope_fields():
    body = build_payload(
        "run.finished",
        {"z": 1, "a": [1, 2]},
        delivery_id="d-1",
        timestamp="2026-01-01T00:00:00+00:00",
    )
    assert b" " not in body  # compact separators
    envelope = json.loads(body)
    assert envelope == {
        "event": "run.finished",
        "delivery_id": "d-1",
        "timestamp": "2026-01-01T00:00:00+00:00",
        "data": {"z": 1, "a": [1, 2]},
    }
    assert body.index(b'"a"') < body.index(b'"z"')  # keys inside data are sorted


def test_payload_is_deterministic_for_fixed_inputs():
    kwargs = {"delivery_id": "same", "timestamp": "t"}
    assert build_payload("a.b", {"k": "v"}, **kwargs) == build_payload("a.b", {"k": "v"}, **kwargs)


def test_payload_generates_delivery_id_and_timestamp_when_omitted():
    envelope = json.loads(build_payload("run.started", {}))
    assert len(envelope["delivery_id"]) == 32
    assert datetime.fromisoformat(envelope["timestamp"]).tzinfo is not None


@pytest.mark.parametrize("event", ["", "Run.Started", "1starts", "has space", "x" * 70])
def test_invalid_event_names_are_rejected(event):
    with pytest.raises(WebhookError, match="invalid event name"):
        build_payload(event, {})


def test_non_mapping_data_is_rejected():
    with pytest.raises(WebhookError, match="mapping"):
        build_payload("run.started", ["not", "a", "mapping"])  # type: ignore[arg-type]


@pytest.mark.parametrize("data", [{"blob": object()}, {"value": float("nan")}])
def test_non_json_data_is_rejected(data):
    with pytest.raises(WebhookError, match="JSON-serializable"):
        build_payload("run.started", data)


def test_oversized_payload_is_rejected():
    with pytest.raises(WebhookError, match="limit"):
        build_payload("run.started", {"blob": "x" * (MAX_PAYLOAD_BYTES + 1)})


def test_signature_matches_independent_hmac_computation():
    body = b'{"event":"x"}'
    expected = "sha256=" + hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()
    assert sign_body(SECRET, body) == expected
    assert sign_body(SECRET.encode(), body) == expected


def test_signature_round_trip_verifies():
    body = build_payload("run.finished", {"status": "ok"})
    signature = sign_body(SECRET, body)
    assert signature.startswith("sha256=")
    assert len(signature) == len("sha256=") + 64
    assert verify_signature(SECRET, body, signature) is True


def test_verification_detects_tampered_body():
    body = build_payload("run.finished", {"amount": 10})
    signature = sign_body(SECRET, body)
    tampered = body.replace(b"10", b"99")
    assert verify_signature(SECRET, tampered, signature) is False


def test_verification_detects_wrong_secret_and_missing_header():
    body = b"payload"
    signature = sign_body(SECRET, body)
    assert verify_signature("another-secret-x", body, signature) is False
    assert verify_signature(SECRET, body, None) is False
    assert verify_signature(SECRET, body, "") is False
    assert verify_signature(SECRET, body, "   ") is False


def test_verification_rejects_signature_without_prefix():
    body = b"payload"
    bare_digest = sign_body(SECRET, body).split("=", 1)[1]
    assert verify_signature(SECRET, body, bare_digest) is False


def test_verification_tolerates_surrounding_whitespace():
    body = b"payload"
    assert verify_signature(SECRET, body, f"  {sign_body(SECRET, body)}  ") is True


def test_verification_uses_constant_time_comparison(monkeypatch):
    calls = []
    original = hmac.compare_digest

    def spy(left, right):
        calls.append((left, right))
        return original(left, right)

    monkeypatch.setattr(webhooks_module.hmac, "compare_digest", spy)
    body = b"payload"
    assert verify_signature(SECRET, body, sign_body(SECRET, body)) is True
    assert len(calls) == 1


def test_verification_never_raises_on_non_ascii_input():
    assert verify_signature(SECRET, b"payload", "sha256=\u00e9\u00e8") is False


@pytest.mark.parametrize("secret", ["short", b"1234567", 12345678])
def test_weak_or_wrong_type_secrets_are_rejected(secret):
    with pytest.raises(WebhookError):
        sign_body(secret, b"body")


# ---------------------------------------------------------------------------
# webhooks: sender behaviour
# ---------------------------------------------------------------------------


class _Recorder:
    """Scripted MockTransport handler that records every request."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return httpx.Response(outcome)


def _sender(recorder, sleeps=None, **kwargs):
    return WebhookSender(
        "https://hooks.example.test/inbound",
        SECRET,
        transport=httpx.MockTransport(recorder),
        sleep=(sleeps.append if sleeps is not None else (lambda _s: None)),
        **kwargs,
    )


def test_successful_delivery_sends_signed_request():
    recorder = _Recorder([200])
    with _sender(recorder, headers={"X-Source": "tests"}) as sender:
        result = sender.send("run.finished", {"status": "completed"})
    assert result.ok is True
    assert result.attempts == 1
    assert result.status_code == 200
    assert result.errors == ()
    request = recorder.requests[0]
    assert request.method == "POST"
    assert request.headers["Content-Type"] == "application/json"
    assert request.headers[EVENT_HEADER] == "run.finished"
    assert request.headers[DELIVERY_HEADER] == result.delivery_id
    assert request.headers["X-Source"] == "tests"
    assert verify_signature(SECRET, request.content, request.headers[SIGNATURE_HEADER]) is True
    assert json.loads(request.content)["data"] == {"status": "completed"}


def test_retry_after_server_error_reuses_identical_body_and_signature():
    sleeps = []
    recorder = _Recorder([500, 200])
    sender = _sender(recorder, sleeps=sleeps, backoff_base=0.5)
    result = sender.send("run.finished", {"n": 1})
    assert result.ok is True
    assert result.attempts == 2
    assert result.errors == ("attempt 1: HTTP 500",)
    assert sleeps == [0.5]
    first, second = recorder.requests
    assert first.content == second.content
    assert first.headers[SIGNATURE_HEADER] == second.headers[SIGNATURE_HEADER]
    assert first.headers[DELIVERY_HEADER] == second.headers[DELIVERY_HEADER]


def test_exhausted_retries_use_exponential_backoff():
    sleeps = []
    recorder = _Recorder([503])
    sender = _sender(recorder, sleeps=sleeps, max_attempts=4, backoff_base=0.5, backoff_factor=2.0)
    result = sender.send("run.finished", {})
    assert result.ok is False
    assert result.attempts == 4
    assert result.status_code == 503
    assert len(result.errors) == 4
    assert sleeps == [0.5, 1.0, 2.0]
    assert len(recorder.requests) == 4


def test_backoff_delay_is_capped():
    sender = WebhookSender(
        "https://h.example.test/x",
        SECRET,
        backoff_base=1.0,
        backoff_factor=10.0,
        max_backoff=5.0,
        transport=httpx.MockTransport(lambda r: httpx.Response(200)),
    )
    assert sender.backoff_delay(1) == 1.0
    assert sender.backoff_delay(2) == 5.0
    assert sender.backoff_delay(50) == 5.0
    with pytest.raises(WebhookError, match="at least 1"):
        sender.backoff_delay(0)
    sender.close()


@pytest.mark.parametrize("status", [400, 404, 301])
def test_client_errors_and_redirects_are_not_retried(status):
    sleeps = []
    recorder = _Recorder([status])
    result = _sender(recorder, sleeps=sleeps).send("run.finished", {})
    assert result.ok is False
    assert result.attempts == 1
    assert result.status_code == status
    assert sleeps == []
    assert len(recorder.requests) == 1


def test_rate_limit_responses_are_retried():
    recorder = _Recorder([429, 200])
    result = _sender(recorder).send("run.finished", {})
    assert result.ok is True
    assert result.attempts == 2
    assert result.errors == ("attempt 1: HTTP 429",)


def test_network_errors_are_retried_and_recorded():
    recorder = _Recorder([httpx.ConnectError("refused"), httpx.ReadTimeout("slow"), 200])
    sleeps = []
    result = _sender(recorder, sleeps=sleeps).send("run.finished", {})
    assert result.ok is True
    assert result.attempts == 3
    assert result.status_code == 200
    assert result.errors[0].startswith("attempt 1: ConnectError")
    assert result.errors[1].startswith("attempt 2: ReadTimeout")
    assert len(sleeps) == 2


def test_persistent_network_failure_reports_no_status_code():
    recorder = _Recorder([httpx.ConnectError("down")])
    result = _sender(recorder, max_attempts=2).send("run.finished", {})
    assert result.ok is False
    assert result.status_code is None
    assert result.attempts == 2
    assert all("ConnectError" in error for error in result.errors)


def test_single_attempt_configuration_never_sleeps():
    sleeps = []
    result = _sender(_Recorder([500]), sleeps=sleeps, max_attempts=1).send("run.finished", {})
    assert result.ok is False
    assert result.attempts == 1
    assert sleeps == []


def test_invalid_payload_fails_before_any_request():
    recorder = _Recorder([200])
    sender = _sender(recorder)
    with pytest.raises(WebhookError):
        sender.send("run.finished", {"bad": object()})
    with pytest.raises(WebhookError):
        sender.send("Bad Event", {})
    assert recorder.requests == []


@pytest.mark.parametrize(
    "url",
    ["ftp://files.example.test/x", "/relative/path", "https://", "not a url"],
)
def test_webhook_url_must_be_absolute_http(url):
    with pytest.raises(WebhookError, match="absolute http"):
        WebhookSender(url, SECRET)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"max_attempts": 0}, "max_attempts"),
        ({"max_attempts": 11}, "max_attempts"),
        ({"max_attempts": True}, "max_attempts"),
        ({"backoff_base": -1}, "backoff_base"),
        ({"backoff_factor": 0.5}, "backoff_factor"),
        ({"backoff_base": 2.0, "max_backoff": 1.0}, "max_backoff must be at least"),
        ({"timeout_s": 0}, "timeout_s"),
    ],
)
def test_sender_configuration_is_validated(kwargs, message):
    with pytest.raises(WebhookError, match=message):
        WebhookSender("https://h.example.test/x", SECRET, **kwargs)


def test_close_only_closes_clients_it_created():
    external = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    sender = WebhookSender("https://h.example.test/x", SECRET, client=external)
    sender.close()
    assert external.is_closed is False
    external.close()

    owned = WebhookSender("https://h.example.test/x", SECRET, transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    with owned:
        pass
    assert owned._client.is_closed is True


def test_sender_exposes_destination_url():
    sender = WebhookSender("https://h.example.test/inbound", SECRET, transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    assert sender.url == "https://h.example.test/inbound"
    sender.close()


# ---------------------------------------------------------------------------
# scheduler: cron parsing
# ---------------------------------------------------------------------------


def test_weekday_range_with_names_is_parsed():
    expr = _cron("*/15 9-17 * * mon-fri")
    assert expr.minutes == frozenset({0, 15, 30, 45})
    assert expr.hours == frozenset(range(9, 18))
    assert expr.days_of_week == frozenset({1, 2, 3, 4, 5})
    assert expr.dom_star is True and expr.dow_star is False


def test_month_names_and_lists_are_case_insensitive():
    expr = _cron("0 0 1 JAN,Jul *")
    assert expr.months == frozenset({1, 7})


def test_step_over_range_and_start_step_forms():
    assert _cron("1-10/3 * * * *").minutes == frozenset({1, 4, 7, 10})
    assert _cron("5/20 * * * *").minutes == frozenset({5, 25, 45})
    assert _cron("0 */6 * * *").hours == frozenset({0, 6, 12, 18})


def test_day_of_week_seven_is_sunday():
    assert _cron("0 0 * * 7").days_of_week == frozenset({0})
    assert _cron("0 0 * * sun").days_of_week == frozenset({0})
    assert _cron("0 0 * * SAT").days_of_week == frozenset({6})
    assert _cron("0 0 * * 5-7").days_of_week == frozenset({5, 6, 0})


def test_expression_source_is_normalised_whitespace():
    assert _cron("  0   12 *  * *  ").source == "0 12 * * *"


@pytest.mark.parametrize(
    "text, message",
    [
        ("* * * *", "expected 5 fields"),
        ("* * * * * *", "expected 5 fields"),
        ("60 * * * *", "outside the allowed range 0-59"),
        ("* 24 * * *", "outside the allowed range 0-23"),
        ("* * 0 * *", "outside the allowed range 1-31"),
        ("* * * 13 *", "outside the allowed range 1-12"),
        ("*/0 * * * *", "step must be a positive integer"),
        ("*/x * * * *", "step must be a positive integer"),
        ("1-5/2/3 * * * *", "step must be a positive integer"),
        ("22-2 * * * *", "runs backwards"),
        ("abc * * * *", "invalid value 'abc'"),
        ("1,,2 * * * *", "empty item"),
        ("* * * foo *", "invalid value 'foo'"),
        ("* * * * fun", "invalid value 'fun'"),
        ("-5 * * * *", "invalid value"),
    ],
)
def test_malformed_expressions_are_rejected(text, message):
    with pytest.raises(CronError, match=message):
        CronExpression.parse(text)


def test_non_string_expression_is_rejected():
    with pytest.raises(CronError, match="must be a string"):
        CronExpression.parse(["0", "0", "*", "*", "*"])  # type: ignore[arg-type]


@pytest.mark.parametrize("text", ["0 0 31 2 *", "0 0 30 2 *", "0 0 31 4,6,9,11 *", "0 0 31 2 */3"])
def test_impossible_day_month_combinations_are_rejected(text):
    with pytest.raises(CronError, match="can never match"):
        CronExpression.parse(text)


@pytest.mark.parametrize("text", ["0 0 31 4,5 *", "0 0 29 2 *", "0 0 30 2 1", "0 0 31 2 mon"])
def test_satisfiable_day_month_combinations_are_accepted(text):
    CronExpression.parse(text)


# ---------------------------------------------------------------------------
# scheduler: matching and next-run computation
# ---------------------------------------------------------------------------


def test_feb_29_fires_only_in_leap_years():
    runs = _cron("0 0 29 2 *").next_runs(datetime(2025, 3, 1), 3)
    assert runs == [datetime(2028, 2, 29), datetime(2032, 2, 29), datetime(2036, 2, 29)]


def test_feb_29_skips_century_years_that_are_not_leap_years():
    assert _cron("0 0 29 2 *").next_run(datetime(2099, 3, 1)) == datetime(2104, 2, 29)


def test_feb_29_on_leap_day_itself_is_strictly_after():
    expr = _cron("0 12 29 2 *")
    assert expr.next_run(datetime(2028, 2, 29, 12, 0)) == datetime(2032, 2, 29, 12, 0)
    assert expr.next_run(datetime(2028, 2, 29, 11, 59)) == datetime(2028, 2, 29, 12, 0)


def test_next_run_is_strictly_after_the_given_minute():
    every_minute = _cron("* * * * *")
    assert every_minute.next_run(datetime(2026, 5, 5, 10, 0, 0)) == datetime(2026, 5, 5, 10, 1)
    assert every_minute.next_run(datetime(2026, 5, 5, 10, 0, 45)) == datetime(2026, 5, 5, 10, 1)


def test_next_run_crosses_month_and_year_boundaries():
    assert _cron("0 0 1 * *").next_run(datetime(2026, 1, 15)) == datetime(2026, 2, 1)
    assert _cron("30 23 31 12 *").next_run(datetime(2026, 12, 31, 23, 31)) == datetime(2027, 12, 31, 23, 30)


def test_next_run_skips_to_next_allowed_hour_and_minute():
    expr = _cron("15,45 8-9 * * *")
    assert expr.next_runs(datetime(2026, 3, 3, 9, 50), 2) == [
        datetime(2026, 3, 4, 8, 15),
        datetime(2026, 3, 4, 8, 45),
    ]


def test_next_run_preserves_timezone():
    utc = timezone.utc
    result = _cron("0 * * * *").next_run(datetime(2026, 1, 1, 10, 30, tzinfo=utc))
    assert result == datetime(2026, 1, 1, 11, 0, tzinfo=utc)
    assert result.tzinfo is utc


def test_day_of_month_and_weekday_combine_with_or_semantics():
    runs = _cron("0 0 13 * 5").next_runs(datetime(2026, 12, 1), 3)
    assert [(run.day, run.weekday()) for run in runs] == [(4, 4), (11, 4), (13, 6)]


def test_weekday_only_is_checked_alone():
    runs = _cron("0 0 * * 1").next_runs(datetime(2026, 12, 1), 2)
    assert all(run.weekday() == 0 for run in runs)


def test_star_day_fields_combine_with_and_semantics():
    runs = _cron("0 0 */2 * 1").next_runs(datetime(2026, 12, 1), 3)
    assert all(run.weekday() == 0 and run.day % 2 == 1 for run in runs)
    assert runs[0] == datetime(2026, 12, 7)


def test_matches_ignores_seconds_and_checks_every_field():
    expr = _cron("30 14 * * *")
    assert expr.matches(datetime(2026, 1, 1, 14, 30, 59)) is True
    assert expr.matches(datetime(2026, 1, 1, 14, 31)) is False
    assert expr.matches(datetime(2026, 1, 1, 15, 30)) is False


def test_next_runs_validates_count_and_type():
    expr = _cron("* * * * *")
    with pytest.raises(CronError, match="between 1 and 1000"):
        expr.next_runs(datetime(2026, 1, 1), 0)
    with pytest.raises(CronError):
        expr.next_runs(datetime(2026, 1, 1), True)
    with pytest.raises(TypeError):
        expr.next_run("2026-01-01")  # type: ignore[arg-type]


def test_iter_runs_yields_increasing_times():
    iterator = _cron("0 */2 * * *").iter_runs(datetime(2026, 1, 1, 0, 30))
    first_three = [next(iterator) for _ in range(3)]
    assert first_three == [datetime(2026, 1, 1, 2), datetime(2026, 1, 1, 4), datetime(2026, 1, 1, 6)]


# ---------------------------------------------------------------------------
# scheduler: job registry and tick semantics
# ---------------------------------------------------------------------------


def test_job_registry_add_remove_and_lookup():
    scheduler = JobScheduler()
    scheduler.add("nightly", "0 2 * * *")
    scheduler.add("hourly", _cron("0 * * * *"))
    assert scheduler.names() == ["hourly", "nightly"]
    assert scheduler.expression_of("nightly").source == "0 2 * * *"
    assert scheduler.next_run("hourly", datetime(2026, 1, 1, 0, 5)) == datetime(2026, 1, 1, 1, 0)
    assert scheduler.remove("nightly") is True
    assert scheduler.remove("nightly") is False
    assert scheduler.names() == ["hourly"]


def test_job_registry_rejects_duplicates_bad_names_and_bad_expressions():
    scheduler = JobScheduler()
    scheduler.add("job", "* * * * *")
    with pytest.raises(SchedulerError, match="already exists"):
        scheduler.add("job", "* * * * *")
    with pytest.raises(SchedulerError, match="non-empty"):
        scheduler.add("  ", "* * * * *")
    with pytest.raises(CronError):
        scheduler.add("broken", "61 * * * *")
    with pytest.raises(SchedulerError, match="no job named"):
        scheduler.expression_of("missing")


def test_tick_returns_only_jobs_matching_the_minute():
    scheduler = JobScheduler()
    scheduler.add("five", "*/5 * * * *")
    scheduler.add("ten", "*/10 * * * *")
    due = scheduler.tick(datetime(2026, 1, 1, 0, 10, 20))
    assert [(item.name, item.scheduled_for) for item in due] == [
        ("five", datetime(2026, 1, 1, 0, 10)),
        ("ten", datetime(2026, 1, 1, 0, 10)),
    ]
    assert scheduler.tick(datetime(2026, 1, 1, 0, 11)) == []


def test_repeated_ticks_within_a_minute_fire_once():
    scheduler = JobScheduler()
    scheduler.add("every", "* * * * *")
    first = scheduler.tick(datetime(2026, 1, 1, 10, 5, 0))
    second = scheduler.tick(datetime(2026, 1, 1, 10, 5, 30))
    third = scheduler.tick(datetime(2026, 1, 1, 10, 5, 59, 999999))
    assert len(first) == 1
    assert second == [] and third == []
    assert len(scheduler.tick(datetime(2026, 1, 1, 10, 6, 0))) == 1


def test_clock_moving_backwards_does_not_refire_a_minute():
    scheduler = JobScheduler()
    scheduler.add("every", "* * * * *")
    assert len(scheduler.tick(datetime(2026, 1, 1, 10, 5))) == 1
    assert len(scheduler.tick(datetime(2026, 1, 1, 10, 4))) == 1
    assert scheduler.tick(datetime(2026, 1, 1, 10, 5, 10)) == []


def test_removed_job_is_no_longer_due():
    scheduler = JobScheduler()
    scheduler.add("gone", "* * * * *")
    scheduler.remove("gone")
    assert scheduler.tick(datetime(2026, 1, 1, 0, 0)) == []


def test_tick_rejects_non_datetime():
    with pytest.raises(TypeError):
        JobScheduler().tick("now")  # type: ignore[arg-type]


def test_concurrent_ticks_in_the_same_minute_fire_each_job_once():
    scheduler = JobScheduler()
    scheduler.add("single", "* * * * *")
    moment = datetime(2026, 6, 1, 8, 30)
    results = []
    lock = threading.Lock()

    def worker():
        fired = scheduler.tick(moment)
        with lock:
            results.extend(fired)

    threads = [threading.Thread(target=worker) for _ in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 1


def test_recent_minute_memory_is_bounded():
    scheduler = JobScheduler()
    scheduler.add("every", "* * * * *")
    start = datetime(2026, 1, 1)
    for offset in range(3000):
        scheduler.tick(start + timedelta(minutes=offset))
    assert len(scheduler.tick(start)) == 1  # minute forgotten long ago, so it may fire again


# ---------------------------------------------------------------------------
# notifications
# ---------------------------------------------------------------------------


def test_placeholders_are_listed_in_order_without_duplicates():
    template = MessageTemplate("t", "Hi {user}, {count} new; {user} again")
    assert template.placeholders == ("user", "count")


def test_render_substitutes_values():
    template = MessageTemplate("greet", "Hello {name}, you have {count} messages.")
    assert template.render({"name": "Ada", "count": 3}) == "Hello Ada, you have 3 messages."


def test_double_braces_render_as_literal_braces():
    template = MessageTemplate("literal", "Use {{name}} as {name} in {{{name}}}")
    assert template.placeholders == ("name",)
    assert template.render({"name": "x"}) == "Use {name} as x in {x}"


def test_missing_values_are_listed():
    template = MessageTemplate("t", "{a} {b} {c}")
    with pytest.raises(TemplateError, match="missing value\\(s\\) for: a, b, c"):
        template.render({})


def test_unknown_value_keys_are_rejected_unless_allowed():
    template = MessageTemplate("t", "{a}")
    with pytest.raises(TemplateError, match="unknown key"):
        template.render({"a": "1", "usr": "typo"})
    assert template.render({"a": "1", "usr": "typo"}, allow_extra=True) == "1"


@pytest.mark.parametrize(
    "body",
    ["{0}", "{user.name}", "{x!r}", "{x:>10}", "{ name }", "stray } brace", "{a-b}", "{unclosed"],
)
def test_malformed_placeholders_are_rejected_at_definition_time(body):
    with pytest.raises(TemplateError, match="malformed placeholder"):
        MessageTemplate("t", body)


def test_values_are_inserted_once_and_never_reexpanded():
    template = MessageTemplate("t", "[{a}]")
    assert template.render({"a": "{a} {b}"}) == "[{a} {b}]"


def test_none_and_scalar_values_are_stringified():
    template = MessageTemplate("t", "{a}|{b}|{c}|{d}")
    assert template.render({"a": None, "b": True, "c": 2.5, "d": "s"}) == "|True|2.5|s"


def test_container_values_are_rejected():
    with pytest.raises(TemplateError, match="must be a str, number, bool or None"):
        MessageTemplate("t", "{a}").render({"a": ["list"]})


def test_control_characters_are_stripped_from_values():
    rendered = MessageTemplate("t", "{a}").render({"a": "ok\x00\x07\x1b[31mred"})
    assert "\x00" not in rendered and "\x07" not in rendered and "\x1b" not in rendered
    assert rendered.startswith("ok")


def test_long_values_are_truncated_with_ellipsis():
    rendered = MessageTemplate("t", "{a}", max_value_length=10).render({"a": "x" * 50})
    assert len(rendered) == 10
    assert rendered.endswith("...")


def test_max_value_length_must_be_reasonable():
    with pytest.raises(TemplateError, match="at least 4"):
        MessageTemplate("t", "{a}", max_value_length=3)


def test_template_name_and_body_are_validated():
    with pytest.raises(TemplateError, match="name"):
        MessageTemplate(" ", "body")
    with pytest.raises(TemplateError, match="body must be a string"):
        MessageTemplate("t", 123)  # type: ignore[arg-type]


def test_values_must_be_a_mapping_with_string_keys():
    template = MessageTemplate("t", "{a}")
    with pytest.raises(TemplateError, match="mapping"):
        template.render(["a"])  # type: ignore[arg-type]
    with pytest.raises(TemplateError, match="keys must be strings"):
        template.render({1: "x"})  # type: ignore[dict-item]


def test_escape_slack_handles_control_characters_in_mrkdwn():
    assert escape_slack("<!channel> & <https://x|y>") == "&lt;!channel&gt; &amp; &lt;https://x|y&gt;"


def test_plain_text_notification_renders_title_and_body():
    template = NotificationTemplate("run", "Run {run_id} {status}", "Goal: {goal}")
    assert template.placeholders == ("run_id", "status", "goal")
    text = template.render_text({"run_id": "r1", "status": "done", "goal": "ship"})
    assert text == "Run r1 done\nGoal: ship"


def test_slack_payload_has_fallback_header_and_escaped_section():
    template = NotificationTemplate("alert", "Alert for {service}", "Message: {detail}")
    payload = template.render_slack({"service": "api", "detail": "<!here> 5 > 3 & done"})
    assert payload["text"].startswith("Alert for api\nMessage: ")
    header, section = payload["blocks"]
    assert header == {"type": "header", "text": {"type": "plain_text", "text": "Alert for api", "emoji": False}}
    assert section["type"] == "section"
    assert section["text"]["type"] == "mrkdwn"
    assert section["text"]["text"] == "Message: &lt;!here&gt; 5 &gt; 3 &amp; done"


def test_slack_header_and_section_respect_length_limits():
    template = NotificationTemplate("big", "{title}", "{body}", max_value_length=5000)
    payload = template.render_slack({"title": "T" * 400, "body": "B" * 4000})
    header, section = payload["blocks"]
    assert len(header["text"]["text"]) == SLACK_HEADER_LIMIT
    assert len(section["text"]["text"]) == SLACK_SECTION_LIMIT
    assert header["text"]["text"].endswith("...")


def test_notification_rejects_missing_and_unknown_keys():
    template = NotificationTemplate("n", "Title {a}", "Body {b}")
    with pytest.raises(TemplateError, match="missing value"):
        template.render_text({"a": "1"})
    with pytest.raises(TemplateError, match="unknown key"):
        template.render_slack({"a": "1", "b": "2", "c": "3"})


def test_notification_with_no_placeholders_renders_static_text():
    template = NotificationTemplate("static", "Daily report", "Nothing to see")
    assert template.render_text({}) == "Daily report\nNothing to see"


def test_template_registry_registers_looks_up_and_renders():
    registry = TemplateRegistry()
    registry.register(NotificationTemplate("welcome", "Welcome {name}", "Glad you are here"))
    registry.register(NotificationTemplate("bye", "Bye {name}", "See you"))
    assert registry.names() == ["bye", "welcome"]
    assert registry.render_text("welcome", {"name": "Lin"}) == "Welcome Lin\nGlad you are here"
    assert registry.render_slack("bye", {"name": "Lin"})["blocks"][0]["text"]["text"] == "Bye Lin"
    with pytest.raises(TemplateError, match="already registered"):
        registry.register(NotificationTemplate("welcome", "x", "y"))
    with pytest.raises(TemplateError, match="no template named"):
        registry.get("unknown")
