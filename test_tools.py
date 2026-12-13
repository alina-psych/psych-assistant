"""Тесты для tools.py. Запуск: python test_tools.py"""
from tools import lookup_glossary, read_notes


def test_glossary_existing():
    result = lookup_glossary("низкая самооценка")
    assert "негативное" in result.lower() or "недостаточно" in result.lower(), result
    print("OK 1 - существующий термин найден")


def test_glossary_missing():
    result = lookup_glossary("квантовая хромодинамика")
    assert "не найден" in result.lower(), result
    print("OK 2 - несуществующий термин")


def test_glossary_empty():
    result = lookup_glossary("")
    assert "не найден" in result.lower(), result
    print("OK 3 - пустой ввод")


def test_notes_existing():
    result = read_notes("definition")
    assert len(result) > 50, result
    assert "самооценк" in result.lower(), result
    print("OK 4 - заметка definition найдена")


def test_notes_missing():
    result = read_notes("nonexistent_topic")
    assert "не найдено" in result.lower(), result
    print("OK 5 - несуществующая заметка")


if __name__ == "__main__":
    test_glossary_existing()
    test_glossary_missing()
    test_glossary_empty()
    test_notes_existing()
    test_notes_missing()
    print("\nALL 5 TESTS PASSED")