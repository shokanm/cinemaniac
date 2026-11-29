"""E-37, E-42–E-44: весь облачный путь с заглушкой и подставными часами."""

import json
from decimal import Decimal
from pathlib import Path

import pytest

from conftest import StubClient, payload
from test_api_error_metadata import api_error
from test_api_limits import FakeClock, limiter, limits
from test_cloud_plan import Tokenizer, cloud, profile, queries


class SequenceClient(StubClient):
    def __init__(self, frames, clock):
        super().__init__()
        self.frames, self.clock, self.times = frames, clock, []
        self.kino_provider = "openai"

    def parse(self, **kwargs):
        self.times.append(self.clock())
        frame = self.frames[len(self.calls)]
        self.error = frame if isinstance(frame, Exception) else None
        self.data = None if self.error else frame
        return super().parse(**kwargs)


def execute(cloud, films, queries, profile, client, gate, **kwargs):
    runs = kwargs.pop("runs", 1)
    plan = cloud.plan_full_catalog(films, queries, profile, Tokenizer(), runs=runs)
    return cloud.run_full(client, profile["model"], films, queries, plan,
                          budget_usd="1", approved=True, runs=runs, limiter=gate, **kwargs)


def test_pacing_every_attempt_across_runs_preserves_order_and_trace(cloud, limits, films, queries, profile):
    clock = FakeClock()
    gate = limiter(limits, clock, rpm=1, tpm=1_000_000)
    client = SequenceClient([payload("test-1"), payload(status="no_match")]*2, clock)
    report = execute(cloud, films, queries, profile, client, gate, runs=2)
    assert client.times == [0, 60, 120, 180]
    assert [row["query"] for row in report["results"]] == [q["query"] for q in queries]*2
    assert report["total"] == report["attempted"] == report["api"]["calls"] == 4
    assert report["unattempted"] == 0 and report["stop_reason"] is None
    assert report["expectations"] == {"passed": 4, "total": 4, "rate": 1.0}
    assert all(row["api_attempted"] for row in report["results"])
    assert report["rate_limits"] == {"rpm": 1, "tpm": 1_000_000,
                                     "max_wait_seconds": 120, "wait_seconds": 180}
    assert len(Path("calls.jsonl").read_text().splitlines()) == 4
    json.dumps(report, allow_nan=False)


def test_tpm_uses_planned_input_plus_output_not_small_usage(cloud, limits, films, queries, profile):
    plan = cloud.plan_full_catalog(films, queries, profile, Tokenizer())
    weights = [row["input_tokens_estimate"] + profile["max_completion_tokens"] for row in plan["results"]]
    clock = FakeClock()
    gate = limiter(limits, clock, rpm=100, tpm=sum(weights)-1)
    client = SequenceClient([payload("test-1"), payload(status="no_match")], clock)
    execute(cloud, films, queries, profile, client, gate)
    assert client.times == [0, 60]  # У заглушки всего 150 usage-токенов, резерв гораздо больше.


def test_all_requests_fit_tpm_before_first_attempt(cloud, limits, films, queries, profile):
    queries = [queries[0], {"query": "Длинное условие "*500, "expect": {"no_match": True}}]
    plan = cloud.plan_full_catalog(films, queries, profile, Tokenizer())
    clock = FakeClock()
    gate = limiter(limits, clock, rpm=100, tpm=plan["results"][-1]["input_tokens_estimate"]+19)
    client = SequenceClient([payload("test-1")], clock)
    with pytest.raises(ValueError):
        execute(cloud, films, queries, profile, client, gate)
    assert client.calls == clock.sleeps == [] and not Path("calls.jsonl").exists()


@pytest.mark.parametrize("headers,delay", [
    ({"Retry-After": "75", "x-ratelimit-reset-tokens": "95s"}, 95),
    ({"Retry-After": "0", "x-ratelimit-reset-project-tokens": "2s"}, 60),
])
def test_transient_429_waits_for_server_and_local_limits_without_retry(cloud, limits, films, queries, profile, headers, delay):
    clock = FakeClock()
    gate = limiter(limits, clock, rpm=1, tpm=1_000_000)
    error = api_error(body={"code": "rate_limit_exceeded"}, headers=headers)
    client = SequenceClient([error, payload(status="no_match")], clock)
    report = execute(cloud, films, queries, profile, client, gate)
    assert client.times == [0, delay]
    assert [call["messages"][-1]["content"].endswith(f"<запрос>{q['query']}</запрос>")
            for call, q in zip(client.calls, queries)] == [True, True]
    assert report["outcomes"] == {"error_429": 1, "no_match": 1}
    assert report["expectations"] == {"passed": 1, "total": 2, "rate": 0.5}
    assert report["stop_reason"] is None and report["attempted"] == 2
    assert report["api"]["tokens"]["total_tokens"]["unknown_calls"] == 1
    assert report["estimated_usage_usd"] is None


def test_missing_or_invalid_delay_uses_sixty_seconds(cloud, limits, films, queries, profile):
    clock = FakeClock()
    gate = limiter(limits, clock, rpm=100, tpm=1_000_000)
    error = api_error(body={"code": "slow_down"}, headers={"Retry-After": "NaN"})
    client = SequenceClient([error, payload(status="no_match")], clock)
    execute(cloud, films, queries, profile, client, gate)
    assert client.times == [0, 60]


@pytest.mark.parametrize("body,reason", [
    ({"code": "insufficient_quota"}, "quota"),
    ({"code": "project_spend_limit_exceeded"}, "quota"),
    ({"code": "unrecognized"}, "unknown_429"),
])
def test_quota_or_unknown_429_stops_without_faking_remaining_cases(cloud, limits, films, queries, profile, body, reason):
    clock = FakeClock()
    gate = limiter(limits, clock, rpm=100, tpm=1_000_000)
    client = SequenceClient([api_error(body=body, headers={"Retry-After": "1"})], clock)
    report = execute(cloud, films, queries, profile, client, gate)
    assert report["stop_reason"] == reason and report["attempted"] == report["unattempted"] == 1
    assert report["total"] == 2 and report["outcomes"] == {"error_429": 1, "not_attempted": 1}
    assert report["expectations"] == {"passed": 0, "total": 2, "rate": 0.0}
    assert report["results"][1] == {"query": queries[1]["query"], "run": 1, "expect": queries[1]["expect"],
                                   "outcome": "not_attempted", "ids": [], "passed": False,
                                   "seconds": 0, "api_attempted": False}
    assert report["results"][0]["api_attempted"] is True
    assert report["api"]["calls"] == len(client.calls) == 1 and clock.sleeps == []
    assert len(Path("calls.jsonl").read_text().splitlines()) == 1
    assert report["api"]["tokens"]["total_tokens"]["unknown_calls"] == 1
    assert report["estimated_usage_usd"] is None
    json.dumps(report, allow_nan=False)


def test_excessive_server_wait_stops_without_shortening_or_sleeping(cloud, limits, films, queries, profile):
    clock = FakeClock()
    gate = limiter(limits, clock, rpm=100, tpm=1_000_000, max_wait_seconds=120)
    client = SequenceClient([api_error(body={"code": "slow_down"}, headers={"Retry-After": "121"})], clock)
    report = execute(cloud, films, queries, profile, client, gate)
    assert report["stop_reason"] == "wait_limit" and report["unattempted"] == 1
    assert len(client.calls) == report["api"]["calls"] == 1 and clock.sleeps == []


def test_wait_limit_before_first_attempt_has_no_journal_or_zero_cost_claim(cloud, limits, films, queries, profile):
    clock = FakeClock()
    gate = limiter(limits, clock, rpm=100, tpm=1_000_000, max_wait_seconds=0)
    gate.defer(1)
    client = SequenceClient([], clock)
    report = execute(cloud, films, queries, profile, client, gate)
    assert report["stop_reason"] == "wait_limit" and report["attempted"] == 0 and report["unattempted"] == 2
    assert report["estimated_usage_usd"] is None and report["expectations"]["passed"] == 0
    assert not Path("calls.jsonl").exists() and client.calls == clock.sleeps == []


def test_other_http_errors_still_continue_once_per_case(cloud, limits, films, queries, profile):
    clock = FakeClock()
    gate = limiter(limits, clock, rpm=100, tpm=1_000_000)
    client = SequenceClient([api_error(status=503), payload(status="no_match")], clock)
    report = execute(cloud, films, queries, profile, client, gate)
    assert client.times == [0, 0] and report["outcomes"] == {"error_503": 1, "no_match": 1}
    assert report["stop_reason"] is None and report["attempted"] == 2


def test_transient_429_without_limiter_stops_instead_of_continuing_unpaced(cloud, films, queries, profile):
    clock = FakeClock()
    client = SequenceClient([api_error(body={"code": "rate_limit_exceeded"})], clock)
    report = execute(cloud, films, queries, profile, client, None)
    assert report["stop_reason"] == "rate_limit" and report["attempted"] == 1
    assert len(client.calls) == 1 and clock.sleeps == []


@pytest.mark.parametrize("reserved", ["-1", "NaN", "Infinity", "bad", True])
def test_invalid_prior_reservation_is_not_a_fresh_budget(cloud, films, queries, profile, reserved):
    plan = cloud.plan_full_catalog(films, queries, profile, Tokenizer())
    with pytest.raises(ValueError):
        cloud.authorize_plan(plan, "1", approved=True, reserved_before_usd=reserved)
    assert not Path("calls.jsonl").exists()


def test_cumulative_budget_includes_prior_reservation_and_exact_boundary(cloud, films, queries, profile):
    plan = cloud.plan_full_catalog(films, queries, profile, Tokenizer())
    prior = Decimal("0.621")
    total = prior + Decimal(plan["ceiling_usd"])
    assert cloud.authorize_plan(plan, str(total), approved=True, reserved_before_usd=str(prior)) is None
    with pytest.raises(ValueError):
        cloud.authorize_plan(plan, str(total-Decimal("0.000000001")), approved=True, reserved_before_usd=str(prior))
    with pytest.raises(PermissionError):
        cloud.authorize_plan(plan, str(total), reserved_before_usd=str(prior))


def test_cumulative_budget_is_checked_by_runner_before_api(cloud, films, queries, profile):
    plan = cloud.plan_full_catalog(films, queries, profile, Tokenizer())
    client = SequenceClient([], FakeClock())
    with pytest.raises(ValueError):
        cloud.run_full(client, profile["model"], films, queries, plan,
                       budget_usd=plan["ceiling_usd"], approved=True, reserved_before_usd="0.01")
    assert not Path("calls.jsonl").exists() and client.calls == []


def test_prior_reservation_is_reported_without_becoming_usage_or_discount(cloud, films, queries, profile):
    profile = {**profile, "input_usd_per_million": "1"}
    plan = cloud.plan_full_catalog(films, queries, profile, Tokenizer())
    client = SequenceClient([payload("test-1"), payload(status="no_match")], FakeClock())
    report = cloud.run_full(client, profile["model"], films, queries, plan, budget_usd="1",
                            approved=True, reserved_before_usd="0.621")
    assert Decimal(report["budget_usd"]) == 1 and Decimal(report["reserved_before_usd"]) == Decimal("0.621")
    assert report["api"]["calls"] == 2 and report["plan"] == plan
