from universal_model.agent.son_agent import SonAgent


def test_agent_compute():
    a = SonAgent(N=10)
    info = a.compute()
    assert info["N"] == 10
    assert info["ID"] >= 0
    assert "warning" in info


def test_agent_recommend_safe():
    a = SonAgent(N=100)
    rec = a.recommend()
    assert "✅" in rec or "⚠️" in rec


def test_agent_inversion_warning():
    a = SonAgent(N=1)
    info = a.compute()
    assert info["inverted"] is True


def test_agent_invalid():
    try:
        SonAgent(N=-1)
    except ValueError:
        pass
    else:
        raise AssertionError("Ожидалось ValueError")
