"""Чистые функции оценки Epic: без файлов, tokenizer, модели и API при импорте."""


def candidate_hit(ids, expect):
    """Попадание хотя бы одного must; None исключает случай из знаменателя.

    no_match не определяет качество отбора: неподходящие кандидаты может
    отклонить следующий шаг. Конечную выдачу проверяет check.evaluate.
    """
    if not expect or expect.get("no_match") or not expect.get("must"):
        return None
    return bool(set(ids).intersection(expect["must"]))


def ensure_context(input_tokens, output_tokens, context_window):
    """Проверяет уже посчитанный промпт и резерв ответа, ничего не отправляет.

    input_tokens должен включать весь промпт выбранной модели, а не только
    JSON каталога. Подсчёт tokenizer и выбор бюджета выполняются до вызова.
    """
    if any(type(value) is not int for value in (input_tokens, output_tokens, context_window)):
        raise ValueError("Размеры контекста и числа токенов должны быть целыми.")
    if input_tokens < 0 or output_tokens < 0 or context_window <= 0:
        raise ValueError("Числа токенов неотрицательны, размер контекста положителен.")
    if input_tokens + output_tokens > context_window:
        raise ValueError("Промпт и резерв ответа превышают контекст выбранной модели.")
