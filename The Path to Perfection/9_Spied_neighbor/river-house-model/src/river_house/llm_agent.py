from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
from .config import ModelConfig, AgentSpec
from .state import State
from .newcomer import NewcomerSpec, predict_newcomer
from .hierarchy import order


@dataclass
class LLMBackend:
    """Абстракция LLM: принимает промпт, возвращает текст."""
    generate: Callable[[str], str]


def build_prompt(cfg: ModelConfig, state: State, prediction: dict) -> str:
    return f"""Ты — аналитик «речной коммуналки». Тебе дан прогноз математической модели.
Не выдумывай новых фактов — интерпретируй только то, что дано.

Зоны: {cfg.zones}
Текущий порядок доминирования: {order(state)}
Прогноз для новичка:
- индекс ниши I_N = {prediction['niche_index']:+.3f}
- предсказанная зона = {prediction['predicted_zone']}
- роль = {prediction['role']}
- стратегия = {prediction['likely_strategy']}

Объясни в 3–5 предложениях:
1) что это значит для дома,
2) будет ли дестабилизация,
3) что делать хозяину (сому).
"""


def interpret_newcomer(cfg: ModelConfig, state: State, nc: NewcomerSpec,
                       backend: LLMBackend) -> dict:
    prediction = predict_newcomer(cfg, state, nc)
    prompt = build_prompt(cfg, state, prediction)
    text = backend.generate(prompt)
    return {"prediction": prediction, "explanation": text}


def mock_backend() -> LLMBackend:
    """Заглушка для тестов и оффлайна."""
    def generate(prompt: str) -> str:
        if "претендент" in prompt:
            return "Новичок — претендент. Ожидается дестабилизация, хозяину стоит усилить контроль подвала."
        return "Новичок вписывается как симбионт. Дом сохраняет равновесие страха."
    return LLMBackend(generate=generate)
