"""Последовательный учёт квот API и безопасные сведения об HTTP-ошибке.

Здесь нет клиента, повторов запросов или чтения настроек аккаунта.
"""

import math
import re
import time
from collections import deque
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime


class LimitWaitExceeded(RuntimeError):
    """Следующая попытка требует ожидания дольше разрешённого."""


def _positive_int(value):
    if type(value) is not int or value <= 0:
        raise ValueError("Квота и резерв токенов должны быть положительными целыми без bool.")
    return value


def _seconds(value):
    try:
        valid = (type(value) in (int, float) and math.isfinite(value) and value >= 0)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("Ожидание должно быть конечным неотрицательным числом без bool.")
    return value


class RequestLimiter:
    """Резервирует попытки и токены в скользящем окне 60 секунд."""

    def __init__(self, rpm, tpm, *, max_wait_seconds=120, clock=time.monotonic, sleep=time.sleep):
        self.rpm = _positive_int(rpm)
        self.tpm = _positive_int(tpm)
        self.max_wait_seconds = _seconds(max_wait_seconds)
        self.waited_seconds = 0.0
        self._clock, self._sleep = clock, sleep
        self._entries = deque()
        self._not_before = float("-inf")

    def defer(self, seconds):
        self._not_before = max(self._not_before, self._clock() + _seconds(seconds))

    def acquire(self, tokens):
        _positive_int(tokens)
        if tokens > self.tpm:
            raise ValueError("Один запрос превышает TPM; ожидание не поможет.")
        now = self._clock()
        self._expire(now)
        count, used = len(self._entries), sum(weight for _, weight in self._entries)
        deadline = max(now, self._not_before)
        # Находим срок, когда освободится достаточно обеих квот.
        for timestamp, weight in self._entries:
            if count < self.rpm and used + tokens <= self.tpm:
                break
            deadline = max(deadline, timestamp + 60)
            count -= 1
            used -= weight
        if deadline - now > self.max_wait_seconds:
            raise LimitWaitExceeded("Необходимая пауза превышает предел ожидания.")

        waited = 0.0
        if deadline > now:
            started = self._clock()
            try:
                while (remaining := deadline - self._clock()) > 0:
                    self._sleep(min(30, remaining))
            finally:
                waited = self._clock() - started
                self.waited_seconds += waited
        now = self._clock()
        self._expire(now)
        self._entries.append((now, tokens))
        return waited

    def _expire(self, now):
        while self._entries and self._entries[0][0] + 60 <= now:
            self._entries.popleft()


_QUOTA_CODES = {
    "insufficient_quota", "billing_hard_limit_reached", "credit_balance_exhausted",
    "organization_spend_limit_exceeded", "project_spend_limit_exceeded", "organization_usage_limit_exceeded",
}
_RATE_CODES = {"rate_limit_exceeded", "slow_down"}
_ERROR_TYPES = {"insufficient_quota", "rate_limit_error", "tokens", "requests", "invalid_request_error"}
_DURATION_PART = re.compile(r"([0-9]+(?:\.[0-9]+)?)(ms|h|m|s)")


def _header_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _retry_after(value, now):
    number = _header_number(value)
    if number is not None:
        return number
    try:
        date = parsedate_to_datetime(value)
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        return max(0, (date - now).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def _duration(value):
    if not isinstance(value, str):
        return None
    value = value.strip()
    parts = list(_DURATION_PART.finditer(value))
    if not parts or "".join(part.group() for part in parts) != value:
        return None
    factors = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
    seconds = sum(float(part[1]) * factors[part[2]] for part in parts)
    return seconds if math.isfinite(seconds) else None


def error_metadata(error, *, now_utc=None):
    """Только разрешённые значения; текст исключения/ответа не копируется."""
    code, error_type = getattr(error, "code", None), getattr(error, "type", None)
    code = code if isinstance(code, str) and code in _QUOTA_CODES | _RATE_CODES else "unknown"
    error_type = error_type if isinstance(error_type, str) and error_type in _ERROR_TYPES else "unknown"
    kind = "other"
    if error.status_code == 429:
        if code in _QUOTA_CODES or error_type == "insufficient_quota":
            kind = "quota"
        elif code in _RATE_CODES or error_type == "rate_limit_error":
            kind = "rate_limit"
        else:
            kind = "unknown"
    result = {"status_code": error.status_code, "code": code, "type": error_type, "kind": kind}
    headers = error.response.headers
    now = now_utc if now_utc is not None else datetime.now(timezone.utc)
    retry_seconds = _retry_after(headers.get("retry-after"), now)
    retry_ms = _header_number(headers.get("retry-after-ms"))
    delays = [value for value in (retry_seconds, retry_ms / 1000 if retry_ms is not None else None)
              if value is not None]
    if delays:
        result["retry_after_seconds"] = max(delays)
    for scope in ("requests", "tokens", "project-tokens"):
        suffix = scope.replace("-", "_")
        reset = _duration(headers.get(f"x-ratelimit-reset-{scope}"))
        if reset is not None:
            result[f"reset_{suffix}_seconds"] = reset
        for field in ("limit", "remaining"):
            value = headers.get(f"x-ratelimit-{field}-{scope}")
            if isinstance(value, str) and re.fullmatch(r"[0-9]+", value.strip()):
                try:
                    result[f"{field}_{suffix}"] = int(value)
                except ValueError:
                    pass  # В том числе строка длиннее допустимого целого Python.
    return result
