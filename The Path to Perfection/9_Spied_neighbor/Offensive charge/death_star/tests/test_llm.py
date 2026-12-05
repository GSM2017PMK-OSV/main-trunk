from death_star.ml.llm_client import LLMClient
from death_star.ml.llm_agents import LLMScout, LLMSniper, LLMCommander

def test_offline_client():
    c = LLMClient(api_key=None)
    assert not c.online
    out = c.chat("sys", "user")
    assert "[offline]" in out

def test_llm_scout_offline():
    a = LLMScout(client=LLMClient(api_key=None))
    assert isinstance(a.act({"n": 4, "q": 1e-3}), str)

def test_llm_commander_fallback():
    a = LLMCommander(client=LLMClient(api_key=None))
    out = a.act({"g": 5})
    assert "strategy" in out.lower() or "Стратегия" in out
