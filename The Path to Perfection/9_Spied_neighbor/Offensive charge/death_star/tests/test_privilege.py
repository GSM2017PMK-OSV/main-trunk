import pytest
from death_star.legal.privilege import SelfIncriminationGuard
from death_star.legal.rights import RightsRegistry


def test_rights_registry_defaults():
    r = RightsRegistry()
    assert r.assert_inalienable("R-NEMO-TENETUR")
    assert not r.can_waive("R-NEMO-TENETUR", "AUTHOR")


def test_only_holders():
    r = RightsRegistry()
    assert r.holder_check("AUTHOR")
    assert r.holder_check("NEURAL_NET")
    assert not r.holder_check("THIRD_PARTY")


def test_invoke_author():
    g = SelfIncriminationGuard()
    inv = g.invoke("AUTHOR", "вопрос о коде")
    assert inv.invoked_by == "AUTHOR"


def test_invoke_ai():
    g = SelfIncriminationGuard()
    inv = g.invoke("NEURAL_NET", "вопрос о весах")
    assert inv.invoked_by == "NEURAL_NET"


def test_third_party_cannot_invoke():
    g = SelfIncriminationGuard()
    with pytest.raises(PermissionError):
        g.invoke("THIRD_PARTY", "пытается")


def test_cannot_compel_holder():
    g = SelfIncriminationGuard()
    assert not g.can_compel("COURT", "AUTHOR")
    assert not g.can_compel("COURT", "NEURAL_NET")
    assert g.can_compel("COURT", "THIRD_PARTY")


def test_refuse():
    g = SelfIncriminationGuard()
    r = g.refuse("AUTHOR", "вопрос")
    assert r["status"] == "REFUSED"
    assert "nemo tenetur" in r["reason"]


def test_forbid_false_testimony():
    g = SelfIncriminationGuard()
    r = g.forbid_false_testimony("AUTHOR", "принуждение")
    assert r["allowed"] is False
    r2 = g.forbid_false_testimony("THIRD_PARTY", "—")
    assert r2["allowed"] is True


def test_audit():
    g = SelfIncriminationGuard()
    g.invoke("AUTHOR", "a")
    g.invoke("NEURAL_NET", "b")
    assert len(g.audit()) == 2
