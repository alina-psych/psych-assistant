"""Инструменты, которые вызывают агенты для поиска в данных."""

import json
import os

GLOSSARY_PATH = "data/glossary.json"
NOTES_DIR = "data/notes"


def lookup_glossary(term: str) -> str:
    """Ищет определение термина в data/glossary.json."""
    if not term or not term.strip():
        return "Термин не найден в глоссарии."
    if not os.path.exists(GLOSSARY_PATH):
        return "Термин не найден в глоссарии."
    try:
        with open(GLOSSARY_PATH, "r", encoding="utf-8") as f:
            glossary = json.load(f)
    except (json.JSONDecodeError, OSError):
        return "Термин не найден в глоссарии."

    term_clean = term.strip().lower()
    for key, value in glossary.items():
        if key.strip().lower() == term_clean:
            return value
    return f"Термин «{term}» не найден в глоссарии."


def read_notes(topic: str) -> str:
    """Читает заметку из data/notes/<topic>.txt."""
    if not topic or not topic.strip():
        return "Заметок по теме не найдено."
    topic_clean = topic.strip().lower()
    if topic_clean.endswith(".txt"):
        topic_clean = topic_clean[:-4]
    if "/" in topic_clean or "\\" in topic_clean or ".." in topic_clean:
        return f"Заметок по теме «{topic}» не найдено."
    path = os.path.join(NOTES_DIR, f"{topic_clean}.txt")
    if not os.path.exists(path):
        return f"Заметок по теме «{topic}» не найдено."
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return f"Заметок по теме «{topic}» не найдено."
    if not text.strip():
        return f"Заметок по теме «{topic}» не найдено."
    return text


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_glossary",
            "description": "Ищет определение психологического термина в глоссарии.",
            "parameters": {
                "type": "object",
                "required": ["term"],
                "properties": {
                    "term": {
                        "type": "string",
                        "description": "Термин, например «низкая самооценка»",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_notes",
            "description": "Читает тематическую заметку. Доступные темы: definition, examples, mechanisms, criticism.",
            "parameters": {
                "type": "object",
                "required": ["topic"],
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Имя темы без .txt: definition, examples, mechanisms или criticism",
                    }
                },
            },
        },
    },
]