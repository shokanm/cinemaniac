import json
from pathlib import Path

import pytest

from conftest import StubClient, payload


def clarification(reason):
    return {"status": "clarify", "reason": reason, "picks": []}


@pytest.mark.parametrize("reason", ["Какой жанр вам интересен?", "уточнение", "Комедия? Драма?", ""])
def test_pick_asks_one_question(kino, films, capsys, reason):
    assert kino.pick(StubClient(clarification(reason)), "m", "что-нибудь", films) == ("clarify", [])
    reply = capsys.readouterr().out.strip()
    assert reply.endswith("?") and reply.count("?") == 1
    if reason == "Какой жанр вам интересен?":
        assert reply == reason
    assert json.loads(Path("calls.jsonl").read_text().splitlines()[-1])["outcome"] == "clarify"


def test_clarify_with_picks_is_invalid(kino, films, capsys):
    client = StubClient(payload("test-1", status="clarify"))
    assert kino.pick(client, "m", "фильм", films) == ("invalid", [])
    assert films[0]["title"] not in capsys.readouterr().out


@pytest.fixture
def session(films):
    from bot import DialogueBot
    films[0]["title"] = "Брат"
    films[1]["title"] = "Брат 2"
    client = StubClient(clarification("Какой жанр вам интересен?"))
    return DialogueBot(client, "m", films), client, films


def last_prompt(client):
    return client.calls[-1]["messages"][-1]["content"]


def offered(client):
    data = last_prompt(client).split("<каталог>", 1)[1].split("</каталог>", 1)[0]
    return [film["id"] for film in json.loads(data)]


def test_answer_and_more_keep_context_and_drop_shown(session):
    bot, client, films = session
    assert bot.reply(1, "хочу кино") == "Какой жанр вам интересен?"
    client.data = payload("test-1")
    assert films[0]["description"] in bot.reply(1, "драма")
    for turn in ("хочу кино", "Какой жанр вам интересен?", "драма"):
        assert turn in last_prompt(client)
    client.data = payload("test-2")
    assert films[1]["description"] in bot.reply(1, " ЕЩЁ ")
    assert "test-1" not in offered(client) and "драма" in last_prompt(client)


def test_exclusions_persist_by_title_chat_and_reset(session):
    bot, client, films = session
    bot.reply(1, "Уже смотрел «Брат 2»")
    client.data = payload("test-1")
    assert films[0]["description"] in bot.reply(1, "Посоветуй драму")
    assert "test-2" not in offered(client)
    client.data = payload("test-3")
    bot.reply(1, "приключение")
    assert offered(client) == ["test-3", "test-4"]
    for chat in (2, 1):
        if chat == 1:
            bot.reply(1, "/start")
        bot.reply(chat, "приключение")
        assert offered(client) == [f["id"] for f in films]


def test_failed_response_does_not_consume_film_and_exhaustion_is_local(session):
    bot, client, films = session
    client.data = payload("test-1", "alien")
    assert films[0]["description"] not in bot.reply(1, "драма")
    client.data = payload("test-1", "test-2", "test-3")
    bot.reply(1, "еще")
    client.data = payload("test-4")
    bot.reply(1, "ещё")
    before = len(client.calls)
    assert "больше" in bot.reply(1, "ещё").lower()
    assert len(client.calls) == before


def test_more_without_query_and_watched_titles(session):
    bot, client, _ = session
    assert "?" in bot.reply(1, "ещё")
    bot.reply(1, "уже смотрела Брат и Брат 2")
    assert not client.calls
    client.data = payload("test-3")
    bot.reply(1, "драма")
    assert offered(client) == ["test-3", "test-4"]


def test_telegram_poll_routes_once_and_advances_offset(session):
    from bot import poll
    bot, client, _ = session
    calls = []
    def api(method, **params):
        calls.append((method, params))
        if method == "sendMessage":
            return {}
        if params.get("offset"):
            raise KeyboardInterrupt
        return [
            {"update_id": 21, "message": {"chat": {"id": 5, "type": "private"}, "text": "кино"}},
            {"update_id": 22, "message": {"chat": {"id": 5, "type": "private"}, "photo": []}},
        ]
    with pytest.raises(KeyboardInterrupt):
        poll(api, bot)
    assert [m for m, _ in calls] == ["getUpdates", "sendMessage", "getUpdates"]
    assert calls[1][1] == {"chat_id": 5, "text": "Какой жанр вам интересен?"}
    assert calls[-1][1]["offset"] == 23
    assert len(client.calls) == 2
