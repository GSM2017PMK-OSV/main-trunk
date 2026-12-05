from death_star.security.core import SecurityCore, ThreatType, ThreatLevel
from death_star.security.smersh import Smersh
from death_star.security.counterintel import CounterIntel
from death_star.security.perimeter import PerimeterDefense
from death_star.security.qrf import QuickReactionForce
from death_star.security.sniper_def import SniperDefense
from death_star.security.integrity import ModelIntegrity
from death_star.security.security_loop import SecurityLoop

def test_threat_level():
    c = SecurityCore()
    assert c.threat_level([ThreatType.MISSILE]) == ThreatLevel.CRITICAL
    assert c.threat_level([ThreatType.SABOTEUR]) == ThreatLevel.HIGH
    assert c.threat_level([]) == ThreatLevel.LOW

def test_smersh_vet():
    s = Smersh(threshold=0.6)
    s.register_agent("a1", "scout")
    r = s.vet("a1", {"anomaly": 0.9})
    assert r["flagged"] is True

def test_perimeter():
    p = PerimeterDefense()
    r = p.intercept(ThreatType.MISSILE)
    assert r["blocked"] is True

def test_qrf():
    q = QuickReactionForce()
    assert q.neutralize(ThreatType.SABOTEUR)["blocked"] is True

def test_sniper():
    s = SniperDefense()
    assert "blocked" in s.counter_snipe()

def test_integrity():
    m = ModelIntegrity()
    m.sign("weights", b"data")
    assert m.verify("weights", b"data") is True
    assert m.verify("weights", b"tampered") is False

def test_security_loop():
    loop = SecurityLoop()
    r = loop.protect([ThreatType.SABOTEUR, ThreatType.SNIPER])
    assert r["level"] == ThreatLevel.HIGH.value
    assert "shields" in r

def test_full_scenario():
    loop = SecurityLoop()
    hist = loop.run([
        [ThreatType.DRONE],
        [ThreatType.SABOTEUR, ThreatType.INSIDER],
        [ThreatType.MISSILE, ThreatType.POISONING],
    ])
    assert len(hist) == 3
    assert loop.summary()["events"] == 3
