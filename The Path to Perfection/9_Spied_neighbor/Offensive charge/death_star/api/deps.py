"""Зависимости API."""

from functools import lru_cache

from ..api.schemas import ConfigIn
from ..config import ModelConfig
from ..ml.llm_client import LLMClient


def make_cfg(c: ConfigIn) -> ModelConfig:
    return ModelConfig(**c.model_dump())


@lru_cache(maxsize=1)
def get_llm() -> LLMClient:
    return LLMClient()
