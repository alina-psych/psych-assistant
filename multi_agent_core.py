"""Пайплайн: Ответчик → Критик → Корректор → Судья."""

from agents import answer_agent, corrector_agent, critic_agent, judge_agent


def run_pipeline(question: str, model: str) -> dict:
    """Прогоняет вопрос через всех четырёх агентов."""
    result = answer_agent(question, model)
    answer = result["answer"]
    steps = result["steps"]

    # Если Ответчик не справился — остальных не вызываем
    if answer.startswith("Ответчик не смог"):
        return {
            "question": question,
            "answer": answer,
            "answer_steps": steps,
            "critique": "",
            "final": answer,
            "judge": {"score": 0, "reason": "Ответчик не справился"},
            "changed": False,
        }

    critique = critic_agent(question, answer, model)
    final = corrector_agent(question, answer, critique, model)
    judge = judge_agent(question, answer, final, model)

    return {
        "question": question,
        "answer": answer,
        "answer_steps": steps,
        "critique": critique,
        "final": final,
        "judge": judge,
        "changed": final.strip() != answer.strip(),
    }