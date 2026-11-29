"""E-37–E-38: подставные часы, вымышленные квоты, без API и настоящих пауз."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def limits():
    return importlib.import_module("api_limits")


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        assert 0 < seconds <= 30
        self.sleeps.append(seconds)
        self.now += seconds


def limiter(limits, clock, **kwargs):
    return limits.RequestLimiter(clock=clock, sleep=clock.sleep, **kwargs)


def test_import_does_not_wait_create_client_or_write_journal(monkeypatch):
    import time

    monkeypatch.setattr(time, "sleep", lambda *_: pytest.fail("Пауза при импорте"))
    module = importlib.import_module("api_limits")
    importlib.reload(module)
    assert not Path("calls.jsonl").exists()


@pytest.mark.parametrize("field,value", [
    ("rpm", 0), ("rpm", True), ("rpm", 1.5), ("rpm", "2"),
    ("tpm", -1), ("tpm", False), ("tpm", None),
    ("max_wait_seconds", -1), ("max_wait_seconds", True),
    ("max_wait_seconds", float("nan")), ("max_wait_seconds", float("inf")),
])
def test_invalid_limits_fail_without_wait(limits, field, value):
    clock = FakeClock()
    options = {"rpm": 2, "tpm": 100, "max_wait_seconds": 120, field: value}
    with pytest.raises(ValueError):
        limiter(limits, clock, **options)
    assert clock.sleeps == []


@pytest.mark.parametrize("tokens", [0, -1, True, 1.5, "20", 101])
def test_invalid_or_oversized_reservation_does_not_consume_capacity(limits, tokens):
    clock = FakeClock()
    gate = limiter(limits, clock, rpm=1, tpm=100)
    with pytest.raises(ValueError):
        gate.acquire(tokens)
    assert gate.acquire(100) == 0 and clock.sleeps == []


def test_rpm_rolling_window_and_exact_boundary(limits):
    clock = FakeClock()
    gate = limiter(limits, clock, rpm=2, tpm=1000)
    assert gate.acquire(1) == 0
    clock.now = 10
    assert gate.acquire(1) == 0
    clock.now = 59
    assert gate.acquire(1) == 1
    assert clock.now == 60 and gate.waited_seconds == 1
    assert gate.acquire(1) == 10
    assert clock.now == 70 and gate.waited_seconds == 11


def test_weighted_tpm_waits_for_enough_tokens_and_rpm(limits):
    clock = FakeClock()
    gate = limiter(limits, clock, rpm=2, tpm=100)
    gate.acquire(30)
    clock.now = 20
    gate.acquire(60)
    clock.now = 30
    # Освобождения первой записи недостаточно: 60+80 всё ещё больше 100.
    assert gate.acquire(80) == 50
    assert clock.now == 80 and gate.waited_seconds == 50


def test_defer_combines_with_local_window_and_never_shortens_deadline(limits):
    clock = FakeClock()
    gate = limiter(limits, clock, rpm=1, tpm=100)
    gate.acquire(100)
    gate.defer(75)
    gate.defer(5)
    assert gate.acquire(100) == 75
    assert sum(clock.sleeps) == gate.waited_seconds == 75
    assert max(clock.sleeps) <= 30


def test_wait_ceiling_is_inclusive_and_excess_does_not_sleep_or_reserve(limits):
    clock = FakeClock()
    gate = limiter(limits, clock, rpm=1, tpm=100, max_wait_seconds=60)
    gate.acquire(100)
    assert gate.acquire(100) == 60
    gate.defer(61)
    with pytest.raises(limits.LimitWaitExceeded):
        gate.acquire(100)
    assert clock.now == 60 and gate.waited_seconds == 60
    # Не было скрытого резервирования отклонённой попытки.
    clock.now = 121
    assert gate.acquire(100) == 0


@pytest.mark.parametrize("delay", [-1, True, float("inf"), float("nan")])
def test_invalid_server_delay_is_rejected(limits, delay):
    clock = FakeClock()
    gate = limiter(limits, clock, rpm=1, tpm=100)
    with pytest.raises(ValueError):
        gate.defer(delay)
    gate.defer(0)
    assert gate.acquire(100) == 0 and clock.sleeps == []


def test_zero_wait_budget_allows_immediate_work_but_not_a_pause(limits):
    clock = FakeClock()
    gate = limiter(limits, clock, rpm=1, tpm=100, max_wait_seconds=0)
    assert gate.acquire(100) == 0
    with pytest.raises(limits.LimitWaitExceeded):
        gate.acquire(1)
    assert clock.sleeps == []
