"""Четыре агента: Ответчик, Критик, Корректор, Судья."""

import json

import requests

from tools import TOOLS, lookup_glossary, read_notes

OLLAMA_URL = "http://localhost:11434/api/chat"
TEMPERATURE = 0.2
MAX_STEPS = 5

# Словарь доступных инструментов для вызова
AVAILABLE_TOOLS = {
    "lookup_glossary": lookup_glossary,
    "read_notes": read_notes,
}


def _call_ollama(model, messages, tools=None):
    """Один запрос к Ollama. Возвращает message из ответа."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": TEMPERATURE},
    }
    if tools:
        payload["tools"] = tools

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=300)
    except requests.exceptions.ConnectionError:
        raise ConnectionError("Ollama не запущена. Запустите приложение Ollama.")
    except requests.exceptions.Timeout:
        raise TimeoutError("Ollama не ответила вовремя.")

    if response.status_code == 404:
        raise requests.exceptions.HTTPError(
            f"Модель «{model}» не найдена. Выполните: ollama pull {model}"
        )
    if response.status_code != 200:
        raise requests.exceptions.HTTPError(
            f"Ollama вернула ошибку {response.status_code}: {response.text[:200]}"
        )

    data = response.json()
    return data.get("message", {})


def _run_with_tools(model, messages, max_steps=MAX_STEPS):
    """Цикл tool calling. Возвращает (финальный текст, список шагов)."""
    steps = []

    for step_num in range(1, max_steps + 1):
        message = _call_ollama(model, messages, tools=TOOLS)
        content = message.get("content") or ""
        tool_calls = message.get("tool_calls") or []

        if not tool_calls:
            return content, steps

        # ВАЖНО: сообщение ассистента с tool_calls добавляем ОДИН РАЗ до цикла по вызовам
        messages.append({
            "role": "assistant",
            "content": content,
            "tool_calls": tool_calls,
        })

        step_tool_calls = []
        for call in tool_calls:
            fn = call.get("function", {})
            name = fn.get("name")
            args = fn.get("arguments")

            # Ollama иногда присылает arguments строкой JSON
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if not isinstance(args, dict):
                args = {}

            func = AVAILABLE_TOOLS.get(name)
            if func is None:
                result = f"Инструмент «{name}» не найден."
            else:
                try:
                    result = func(**args)
                except TypeError as e:
                    result = f"Ошибка аргументов инструмента: {e}"
                except Exception as e:
                    result = f"Ошибка инструмента: {e}"

            step_tool_calls.append({"name": name, "args": args, "result": result})

            # результат инструмента добавляем с ролью tool и полем tool_name
            messages.append({
                "role": "tool",
                "content": str(result),
                "tool_name": name,
            })

        steps.append({
            "step": step_num,
            "tool_calls": step_tool_calls,
            "assistant_content": content,
        })

    return "Не удалось получить финальный ответ за отведённое число шагов.", steps


def answer_agent(question: str, model: str) -> dict:
    """Ответчик. Отвечает на вопрос, вызывая инструменты при необходимости."""
    system_prompt = (
        "Ты — Ответчик, психологический ассистент по теме «психотерапия семьи "
        "и низкая самооценка в паре». Отвечай кратко и по делу, опираясь на "
        "глоссарий и заметки. Если нужен термин — вызывай lookup_glossary. "
        "Если нужны примеры или механизмы — вызывай read_notes с темой "
        "definition, examples, mechanisms или criticism. Не выдумывай факты. "
        "Не давай медицинских диагнозов. В конце добавь фразу: "
        "«Это информация, а не замена консультации специалиста»."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]

    try:
        answer, steps = _run_with_tools(model, messages)
    except Exception as e:
        return {"answer": f"Ответчик не смог ответить: {e}", "steps": []}

    if not answer or not answer.strip():
        answer = "Ответчик не смог сформулировать ответ."

    return {"answer": answer, "steps": steps}


def critic_agent(question: str, answer: str, model: str) -> str:
    """Критик. Ищет ошибки, галлюцинации, слишком категоричные советы."""
    system_prompt = (
        "Ты — Критик. Проверь ответ Ответчика. Ищи: фактические ошибки, "
        "галлюцинации, слишком категоричные советы, расхождения определений "
        "с глоссарием. ОБЯЗАТЕЛЬНО: для каждого термина из ответа вызови "
        "lookup_glossary и сверь определение. Если определение расходится, "
        "напиши: «Определение термина «X» расходится с глоссарием: в ответе — "
        "«...», в глоссарии — «...».». Не переписывай ответ. Просто перечисли "
        "проблемы списком. Если проблем нет — напиши ровно: «Проблем не найдено»."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Вопрос: {question}\n\nОтвет Ответчика:\n{answer}"},
    ]

    try:
        critique, _ = _run_with_tools(model, messages)
    except Exception as e:
        return f"Критик не смог проверить ответ: {e}"

    if not critique or not critique.strip():
        return "Проблем не найдено"
    return critique


def corrector_agent(question: str, answer: str, critique: str, model: str) -> str:
    """Корректор. Переписывает ответ с учётом замечаний Критика."""
    if "Проблем не найдено" in critique:
        return answer

    system_prompt = (
        "Ты — Корректор. Перепиши ответ Ответчика с учётом замечаний Критика. "
        "Не добавляй фактов, которых не было в исходном ответе или в глоссарии. "
        "Сохрани структуру и смысл, исправь только то, на что указал Критик. "
        "Верни только итоговый текст ответа, без пояснений."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": (
            f"Вопрос: {question}\n\n"
            f"Исходный ответ:\n{answer}\n\n"
            f"Замечания Критика:\n{critique}"
        )},
    ]

    try:
        message = _call_ollama(model, messages)
        final = (message.get("content") or "").strip()
    except Exception as e:
        return f"{answer}\n\n(Корректор не смог переписать ответ: {e})"

    return final if final else answer


def judge_agent(question: str, answer: str, final_answer: str, model: str) -> dict:
    """Судья. Оценивает, насколько итоговый ответ лучше исходного."""
    system_prompt = (
        "Ты — Судья. Оцени, насколько итоговый ответ лучше исходного. "
        "Верни ТОЛЬКО JSON без пояснений: "
        '{"score": <число от 1 до 10>, "reason": "<одно предложение>"} '
        "1–5 — не лучше, 6–10 — лучше."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": (
            f"Вопрос: {question}\n\n"
            f"Исходный ответ:\n{answer}\n\n"
            f"Итоговый ответ:\n{final_answer}"
        )},
    ]

    try:
        message = _call_ollama(model, messages)
        raw = (message.get("content") or "").strip()
    except Exception as e:
        return {"score": 0, "reason": f"Судья недоступен: {e}"}

    # Вырезаем JSON из возможного текста
    start = raw.find("{")
    end = raw.rfind("}")
    candidate = raw[start:end + 1] if start != -1 and end != -1 and end > start else raw

    try:
        data = json.loads(candidate)
        score = int(data.get("score", 0))
        reason = str(data.get("reason", ""))
    except (json.JSONDecodeError, ValueError, TypeError):
        return {"score": 0, "reason": raw}

    if score < 1 or score > 10:
        score = 0
    return {"score": score, "reason": reason}