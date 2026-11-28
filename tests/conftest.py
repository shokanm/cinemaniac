"""Изоляция unit-тестов: никакой сети, настоящего клиента и общего журнала."""

import importlib
import socket
from types import SimpleNamespace

import openai
import pytest
from openai.types.chat import ChatCompletion


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("Unit-тест попытался обратиться к сети или создать OpenAI")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(openai, "OpenAI", forbidden)
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL", "KINO_PROVIDER"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def kino():
    return importlib.import_module("kino")


@pytest.fixture
def films():
    # Эти вымышленные фильмы существуют только в тестах, не в films.json.
    return [
        {"id": f"test-{n}", "title": f"Тестовое кино {n}", "year": 1990 + n,
         "minutes": 80 + n, "genres": ["драма"], "countries": ["Казахстан"],
         "languages": ["казахский"], "description": f"Описание тестового фильма {n}."}
        for n in range(1, 5)
    ]


def payload(*ids, status="ok"):
    return {"status": status, "reason": "Тестовая причина",
            "picks": [{"film_id": fid, "why": f"Причина для {fid}"} for fid in ids]}


class StubClient:
    """Вызывает переданную Pydantic-схему; никаких запросов в API."""

    def __init__(self, data=None, *, error=None, refusal=None, missing_parsed=False,
                 usage=True, finish="stop", filter_data=None):
        self.data = data
        self.filter_data = filter_data if filter_data is not None else {}
        self.error = error
        self.refusal = refusal
        self.missing_parsed = missing_parsed
        self.usage = usage
        self.finish = finish
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self.parse))

    def completion(self):
        return ChatCompletion.model_validate({
            "id": "unit-completion", "object": "chat.completion", "created": 1,
            "model": "unit-response-model", "choices": [{"index": 0,
                "finish_reason": self.finish,
                "message": {"role": "assistant", "content": None,
                            "refusal": self.refusal}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 30,
                      "total_tokens": 150} if self.usage else None,
        })

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        completion = self.completion()
        if self.finish == "length":
            raise openai.LengthFinishReasonError(completion=completion)
        parsed = None
        if not self.refusal and not self.missing_parsed:
            schema = kwargs["response_format"]
            # Базовые проверки выдачи используют отсутствие условий; отдельная
            # RareClient проверяет явно заданные фильтры и ошибки каждого шага.
            data = self.filter_data if "max_minutes" in schema.model_fields else self.data
            parsed = schema.model_validate(data)
        message = SimpleNamespace(parsed=parsed, refusal=self.refusal, content=None)
        return SimpleNamespace(id=completion.id, usage=completion.usage,
                               choices=[SimpleNamespace(message=message,
                                                        finish_reason=self.finish)])
