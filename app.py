"""Streamlit-интерфейс мультиагентного ассистента психолога."""

import json
import os

import pandas as pd
import requests
import streamlit as st

from multi_agent_core import run_pipeline

OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
DEFAULT_MODELS = ["qwen2.5:3b", "qwen2.5:7b"]
GLOSSARY_PATH = "data/glossary.json"
NOTES_DIR = "data/notes"
TEST_QUESTIONS_PATH = "test_questions.json"

SYSTEM_PROMPT = (
    "Ты — мультиагентный ассистент психолога по теме «психотерапия семьи "
    "и низкая самооценка в паре». Ты не заменяешь специалиста."
)


@st.cache_data
def load_glossary():
    """Загружает glossary.json с кэшированием."""
    if not os.path.exists(GLOSSARY_PATH):
        return None
    try:
        with open(GLOSSARY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def get_available_models():
    """Список моделей из Ollama. Если недоступна — fallback."""
    try:
        r = requests.get(OLLAMA_TAGS_URL, timeout=5)
        if r.status_code == 200:
            names = [m.get("name", "") for m in r.json().get("models", [])]
            filtered = [n for n in names if n and "embed" not in n.lower()]
            if filtered:
                return filtered, True
    except requests.exceptions.RequestException:
        pass
    return DEFAULT_MODELS, False


def init_state():
    """Инициализация session_state."""
    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


# ==== НАСТРОЙКА СТРАНИЦЫ ====
st.set_page_config(page_title="Мультиагентный ассистент психолога", page_icon="🧠")
init_state()

# Проверка данных
if not os.path.exists(GLOSSARY_PATH):
    st.warning("⚠️ glossary.json не найден в data/")
if not os.path.isdir(NOTES_DIR):
    st.warning("⚠️ Папка data/notes/ не найдена")

# ==== САЙДБАР ====
with st.sidebar:
    st.header("⚙️ Настройки")

    models, ollama_ok = get_available_models()
    selected_model = st.selectbox("Модель", models)

    show_steps = st.checkbox("Показывать шаги Ответчика", value=True)
    use_judge = st.checkbox("Вызывать судью", value=True)

    if st.button("Очистить историю"):
        st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        st.session_state.pending_question = None
        st.rerun()

    if not ollama_ok:
        st.info("Ollama недоступна — это демо-режим. Полная версия работает локально.")

# ==== ЗАГОЛОВКИ ====
st.title("🧠 Мультиагентный ассистент психолога")
st.subheader("Тема: психотерапия семьи, низкая самооценка в паре")
st.caption("⚠️ Ассистент не заменяет консультацию специалиста. Ответы носят информационный характер.")

# ==== ВКЛАДКИ ====
tab_chat, tab_eval = st.tabs(["💬 Чат", "📊 Оценка"])

# ==== ВКЛАДКА ЧАТ ====
with tab_chat:
    # Пустое состояние
    if len(st.session_state.messages) <= 1 and st.session_state.pending_question is None:
        st.markdown("### Примеры вопросов:")
        examples = [
            "Что такое низкая самооценка?",
            "Что означает чтение мыслей в паре?",
            "Что такое пакт выживания?",
            "Почему Мэри и Джо разочаровались друг в друге?",
        ]
        cols = st.columns(2)
        for i, q in enumerate(examples):
            if cols[i % 2].button(q, key=f"example_{i}"):
                st.session_state.pending_question = q
                st.rerun()

    # История чата (кроме системного)
    for msg in st.session_state.messages[1:]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_question = st.chat_input("Ваш вопрос:")

    # Обработка вопроса (из поля или из кнопки-примера)
    question = user_question or st.session_state.pending_question
    if question:
        st.session_state.pending_question = None
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Агенты работают…"):
                try:
                    result = run_pipeline(question, selected_model)
                except ConnectionError:
                    st.error("Ollama не запущена. Запустите приложение Ollama.")
                    st.stop()
                except requests.exceptions.HTTPError as e:
                    st.error(f"Ошибка HTTP: {e}. Подсказка: ollama pull {selected_model}")
                    st.stop()
                except Exception as e:
                    st.error(f"Ошибка: {e}")
                    st.stop()

            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown("**1. Ответчик**")
                st.write(result["answer"])
                if show_steps and result["answer_steps"]:
                    with st.expander("🔧 Шаги"):
                        for s in result["answer_steps"]:
                            for tc in s["tool_calls"]:
                                st.markdown(f"**{tc['name']}**  \nаргументы: `{tc['args']}`")
                                st.caption(f"результат: {str(tc['result'])[:300]}")
            with col2:
                st.markdown("**2. Критик**")
                st.write(result["critique"] or "—")
            with col3:
                st.markdown("**3. Корректор**")
                st.write(result["final"] or "—")
                if result["changed"]:
                    st.success("Корректор улучшил ответ")
                else:
                    st.info("Критик не нашёл проблем")

            if use_judge and result["judge"].get("score"):
                st.metric("Оценка судьи", f"{result['judge']['score']}/10")
                if result["judge"].get("reason"):
                    st.caption(result["judge"]["reason"])

        # Сохраняем в историю финальный ответ
        st.session_state.messages.append({"role": "assistant", "content": result["final"]})

# ==== ВКЛАДКА ОЦЕНКА ====
with tab_eval:
    if not ollama_ok:
        st.info("📊 Оценка доступна только при локальном запуске. См. README.")
    else:
        if not os.path.exists(TEST_QUESTIONS_PATH):
            st.warning("test_questions.json не найден.")
        else:
            with open(TEST_QUESTIONS_PATH, "r", encoding="utf-8") as f:
                test_questions = json.load(f)

            if st.button("Прогнать все"):
                rows = []
                progress = st.progress(0.0)
                for i, item in enumerate(test_questions):
                    q = item["question"]
                    try:
                        r = run_pipeline(q, selected_model)
                    except Exception as e:
                        st.error(f"Ошибка на вопросе «{q}»: {e}")
                        continue
                    rows.append({
                        "Вопрос": q,
                        "Найден": len(r["answer_steps"]) > 0,
                        "Критик нашёл": "Проблем не найдено" not in r["critique"],
                        "Корректор изменил": r["changed"],
                        "Оценка судьи": r["judge"].get("score", 0),
                    })
                    progress.progress((i + 1) / len(test_questions))

                if rows:
                    df = pd.DataFrame(rows)
                    st.dataframe(df)
                    scores = [r["Оценка судьи"] for r in rows if r["Оценка судьи"] > 0]
                    avg = sum(scores) / len(scores) if scores else 0
                    pct = sum(1 for r in rows if r["Критик нашёл"]) / len(rows) * 100
                    c1, c2 = st.columns(2)
                    c1.metric("Средняя оценка", f"{avg:.1f}/10")
                    c2.metric("Доля случаев, где Критик нашёл проблемы", f"{pct:.0f}%")