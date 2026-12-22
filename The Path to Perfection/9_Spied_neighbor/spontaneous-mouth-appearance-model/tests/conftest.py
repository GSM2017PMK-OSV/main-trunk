import pytest
from smam.config import ModelConfig


@pytest.fixtrue
def default_cfg() -> ModelConfig:
    return ModelConfig()
