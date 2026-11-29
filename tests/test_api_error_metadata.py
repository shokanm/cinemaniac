"""E-39–E-41: настоящие классы исключений SDK, вымышленные ответы HTTP."""

import json
from datetime import datetime, timezone
from pathlib import Path

import openai
import pytest

try:
    import httpx2 as httpx
except ImportError:
    import httpx

from conftest import StubClient, payload
from test_api_limits import limits
from test_cloud_plan import cloud


NOW = datetime(2026, 11, 29, tzinfo=timezone.utc)


def api_error(*, status=429, body=None, headers=None):
    request = httpx.Request("POST", "https://unit.invalid/chat/completions",
                            headers={"Authorization": "Bearer unit-secret-never-copy"})
    response = httpx.Response(status, request=request, headers=headers or {})
    cls = openai.RateLimitError if status == 429 else openai.APIStatusError
    return cls("unit-secret-never-copy in SDK message", response=response, body=body)


@pytest.mark.parametrize("code,kind", [
    ("rate_limit_exceeded", "rate_limit"), ("slow_down", "rate_limit"),
    ("insufficient_quota", "quota"), ("billing_hard_limit_reached", "quota"),
    ("credit_balance_exhausted", "quota"), ("organization_spend_limit_exceeded", "quota"),
    ("project_spend_limit_exceeded", "quota"), ("organization_usage_limit_exceeded", "quota"),
])
def test_known_429_code_classifies_without_message(limits, code, kind):
    result = limits.error_metadata(api_error(body={"code": code, "type": "tokens",
                                                   "message": "unit-secret-never-copy"}), now_utc=NOW)
    assert result == {"status_code": 429, "code": code, "type": "tokens", "kind": kind}


@pytest.mark.parametrize("body", [None, "unit-secret-never-copy", [],
                                   {"code": "unit-secret-never-copy", "type": {"unsafe": "value"}}])
def test_malformed_or_unknown_body_stays_unknown_and_safe(limits, body):
    result = limits.error_metadata(api_error(body=body), now_utc=NOW)
    assert result == {"status_code": 429, "code": "unknown", "type": "unknown", "kind": "unknown"}


@pytest.mark.parametrize("status,body,kind", [
    (429, {"type": "insufficient_quota"}, "quota"),
    (429, {"type": "rate_limit_error"}, "rate_limit"),
    (429, {"code": "slow_down", "type": "insufficient_quota"}, "quota"),
    (503, {"code": "insufficient_quota"}, "other"),
])
def test_type_fallback_quota_priority_and_non_429(limits, status, body, kind):
    assert limits.error_metadata(api_error(status=status, body=body), now_utc=NOW)["kind"] == kind


def test_only_allowlisted_numeric_headers_are_retained(limits):
    error = api_error(body={"code": "rate_limit_exceeded"}, headers={
        "Retry-After": "4", "retry-after-ms": "6000",
        "X-RateLimit-Reset-Requests": "1m2.5s", "x-ratelimit-reset-tokens": "2h3m4s500ms",
        "x-ratelimit-reset-project-tokens": "100ms",
        "x-ratelimit-limit-requests": "12", "x-ratelimit-limit-tokens": "400000",
        "x-ratelimit-remaining-requests": "0", "x-ratelimit-remaining-tokens": "100",
        "x-ratelimit-limit-project-tokens": "500000", "x-ratelimit-remaining-project-tokens": "200",
        "Authorization": "unit-secret-never-copy", "x-custom": "unit-secret-never-copy",
    })
    result = limits.error_metadata(error, now_utc=NOW)
    assert result == {"status_code": 429, "code": "rate_limit_exceeded", "type": "unknown", "kind": "rate_limit",
                      "retry_after_seconds": 6, "reset_requests_seconds": 62.5,
                      "reset_tokens_seconds": 7384.5, "reset_project_tokens_seconds": 0.1,
                      "limit_requests": 12, "limit_tokens": 400000,
                      "remaining_requests": 0, "remaining_tokens": 100,
                      "limit_project_tokens": 500000, "remaining_project_tokens": 200}
    assert "unit-secret" not in json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("value,expected", [
    ("Sun, 29 Nov 2026 00:00:12 GMT", 12), ("Sat, 28 Nov 2026 00:00:00 GMT", 0), ("0", 0),
])
def test_retry_after_http_date_or_zero(limits, value, expected):
    result = limits.error_metadata(api_error(headers={"Retry-After": value}), now_utc=NOW)
    assert result["retry_after_seconds"] == expected


@pytest.mark.parametrize("bad", ["-1", "NaN", "Infinity", "1e9999", "not-a-duration"])
def test_bad_headers_do_not_crash_or_leak_raw_values(limits, bad):
    result = limits.error_metadata(api_error(headers={
        "Retry-After": bad, "retry-after-ms": bad,
        "x-ratelimit-reset-tokens": bad, "x-ratelimit-remaining-tokens": bad,
    }), now_utc=NOW)
    assert result == {"status_code": 429, "code": "unknown", "type": "unknown", "kind": "unknown"}


def test_complete_retains_legacy_tuple_and_clears_collector_on_next_call(kino, limits):
    details = {"stale": "must disappear"}
    client = StubClient(error=api_error(body={"code": "insufficient_quota"}))
    assert kino._complete(client, "passed-model", [], kino.Selection, error_metadata=details) == (None, "error_429")
    assert details["kind"] == "quota" and "stale" not in details
    client.error, client.data = None, payload("test-1")
    completion, outcome = kino._complete(client, "passed-model", [], kino.Selection, error_metadata=details)
    assert outcome is None and completion is not None and details == {}
    assert len(client.calls) == 2 and not Path("calls.jsonl").exists()


def test_full_pick_logs_safe_429_once_without_usage_or_partial_print(cloud, films, capsys):
    client = StubClient(error=api_error(body={"code": "rate_limit_exceeded", "type": "tokens",
                                            "message": "unit-secret-never-copy"},
                                       headers={"Retry-After": "7", "Authorization": "unit-secret-never-copy"}))
    client.kino_provider = "openai"
    assert cloud.pick_full(client, "passed-model", "passed-query", films) == ("error_429", [])
    text = capsys.readouterr().out
    journal = Path("calls.jsonl").read_text()
    assert len(client.calls) == len(journal.splitlines()) == 1
    row = json.loads(journal)
    assert row["api_error"] == {"status_code": 429, "code": "rate_limit_exceeded", "type": "tokens",
                                "kind": "rate_limit", "retry_after_seconds": 7}
    assert row.get("usage") is None and row.get("usd") is None
    assert "unit-secret" not in text + journal
    assert all(film["title"] not in text for film in films)


def test_successful_full_pick_does_not_add_api_error(cloud, films):
    assert cloud.pick_full(StubClient(payload("test-1")), "m", "q", films) == ("ok", ["test-1"])
    assert "api_error" not in json.loads(Path("calls.jsonl").read_text())
