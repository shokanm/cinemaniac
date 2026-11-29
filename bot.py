"""Telegram-бот Киноманьяк. Запуск: uv run bot.py."""

import json
import os
import re
import time
from dataclasses import dataclass, field
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import dotenv_values

from config import Settings, create_client
from kino import ROOT, load_films, recommend


WELCOME = "Какой фильм хотите посмотреть? Можно указать жанр, язык или длительность."
WATCHED = re.compile(r"\bуже\s+(?:смотрел[аи]?|видел[аи]?)\b\s*[:—-]?\s*", re.I)


@dataclass
class Conversation:
    query: str = ""
    question: str = ""
    excluded: set = field(default_factory=set)


class DialogueBot:
    def __init__(self, client, model, films):
        self.client = client
        self.model = model
        self.films = films
        self.chats = {}
        self.titles = {}
        for film in films:
            self.titles.setdefault(film["title"].casefold(), set()).add(film["id"])
        titles = "|".join(re.escape(t) for t in sorted(self.titles, key=len, reverse=True))
        self.title_pattern = re.compile(r'^[«"“]?(' + titles + r')(?!\w)[»"”]?', re.I)

    def _watched(self, text, state):
        """Извлекает перечисление названий, сохраняя остальные слова запроса."""
        def remove(match):
            tail = match.group(1)
            found = False
            while tail:
                title = self.title_pattern.match(tail)
                if not title:
                    break
                state.excluded.update(self.titles[title[1].casefold()])
                found = True
                tail = re.sub(r"^\s*(?:,\s*|и\s+)", "", tail[title.end():], count=1).lstrip()
            return tail if found else match[0]

        return re.sub(WATCHED.pattern + r"([^\n;]*)", remove, text, flags=re.I).strip(" ,;.!—-")

    def reply(self, chat_id, text):
        text = text.strip()
        if text == "/start":
            self.chats.pop(chat_id, None)
            return WELCOME
        state = self.chats.setdefault(chat_id, Conversation())
        requested = self._watched(text, state)
        if not requested:
            return "Учту просмотренные фильмы. " + (state.question or 'Напишите запрос или «ещё».')
        if requested.casefold().replace("ё", "е") == "еще":
            if state.question or not state.query:
                return state.question or WELCOME
        else:
            if state.question:
                state.query += f"\nВопрос: {state.question}\nОтвет: {requested}"
            else:
                state.query = requested
            state.question = ""
        available = [film for film in self.films if film["id"] not in state.excluded]
        if not available:
            return "Больше фильмов в этом каталоге нет. Начать заново можно командой /start."
        outcome, ids, message = recommend(self.client, self.model, state.query, available)
        if outcome == "ok":
            state.excluded.update(ids)
        elif outcome == "clarify":
            state.question = message
        return message


class TelegramError(RuntimeError):
    """Ошибка транспорта без URL с токеном."""


def telegram_api(token):
    def call(method, **params):
        request = Request(f"https://api.telegram.org/bot{token}/{method}",
                          data=json.dumps(params).encode(), headers={"Content-Type": "application/json"})
        while True:
            try:
                with urlopen(request, timeout=50) as response:
                    body = json.load(response)
            except HTTPError as error:
                if error.code == 429:
                    details = json.loads(error.read())
                    time.sleep(max(1, details.get("parameters", {}).get("retry_after", 5)))
                    continue
                if error.code < 500:
                    raise TelegramError(f"Telegram отклонил {method} (HTTP {error.code}).") from None
            except (URLError, TimeoutError, HTTPException, ConnectionError):
                pass
            else:
                if body.get("ok"):
                    return body["result"]
                raise TelegramError(f"Telegram отклонил {method}.")
            time.sleep(3)
    return call


def poll(api, bot):
    offset = 0
    while True:
        for update in api("getUpdates", offset=offset, timeout=30, allowed_updates=["message"]):
            if update["update_id"] < offset:
                continue
            message = update.get("message", {})
            chat = message.get("chat", {})
            text = message.get("text")
            if chat.get("type") == "private" and isinstance(text, str) and text.strip():
                reply = bot.reply(chat["id"], text)
                for start in range(0, len(reply), 2000):
                    api("sendMessage", chat_id=chat["id"], text=reply[start:start + 2000])
            offset = update["update_id"] + 1


def main():
    token = os.getenv("TELEGRAM_BOT_TOKEN") or dotenv_values(ROOT / ".env", interpolate=False).get("TELEGRAM_BOT_TOKEN")
    if not token:
        print("Для запуска добавьте TELEGRAM_BOT_TOKEN в .env проекта.")
        return 2
    settings = Settings(provider="ollama", base_url="http://127.0.0.1:11434/v1",
                        model="qwen3.5:4b", api_key="ollama")
    try:
        films = load_films(ROOT / "films.json")
        with create_client(settings) as client:
            poll(telegram_api(token), DialogueBot(client, settings.model, films))
    except KeyboardInterrupt:
        return 0
    except (TelegramError, ValueError) as error:
        print(error if isinstance(error, TelegramError) else "Проверьте каталог и настройки бота.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
