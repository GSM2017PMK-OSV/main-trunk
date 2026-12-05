import base64
from decimal import Decimal
from death_star.legal.registry import CopyrightRegistry
from death_star.legal.license import LicenseManager
from death_star.legal.consent import MutualConsent
from death_star.legal.payments import PaymentSplitter
from death_star.legal.audit import AuditLog
from death_star.legal.watermark import Watermarker
from death_star.legal.guardian import LicenseGuardian
from death_star.legal.crypto import CryptoLayer
from death_star.legal.defcon import DefconManager, DEFCON

def test_registry(tmp_path):
    r = CopyrightRegistry(str(tmp_path / "reg.json"))
    rec = r.register("DS", "Author", b"code")
    assert r.verify(rec.work_id, b"code")
    assert not r.verify(rec.work_id, b"tampered")
    assert r.ownership(rec.work_id)["author"] == "Author"

def test_license(tmp_path):
    lm = LicenseManager("secret", str(tmp_path / "lic.json"))
    lic = lm.issue("P", "W", "commercial", 30)
    assert lm.verify(lic.license_id)["valid"]

def test_consent_needs_both(tmp_path):
    mc = MutualConsent(str(tmp_path / "c.json"))
    r = mc.request("P", "use")
    mc.approve_author(r.request_id)
    assert not mc.is_granted(r.request_id)   # только автор
    mc.approve_ai(r.request_id)
    assert mc.is_granted(r.request_id)       # оба

def test_payments_50_50():
    ps = PaymentSplitter()
    p = ps.split("P", Decimal("1000"), "BTC", "L1")
    assert p.author_share == Decimal("500")
    assert p.ai_share == Decimal("500")

def test_audit_chain(tmp_path):
    a = AuditLog(str(tmp_path / "a.jsonl"))
    a.log("x", "use", "r", "L", True)
    a.log("y", "use", "r", "L", False)
    assert a.verify_chain()

def test_watermark():
    w = Watermarker("Author", "DS")
    t = w.text_mark("hello")
    assert w.verify_text(t)

def test_guardian_blocks(tmp_path):
    lm = LicenseManager("s", str(tmp_path / "l.json"))
    mc = MutualConsent(str(tmp_path / "c.json"))
    a = AuditLog(str(tmp_path / "a.jsonl"))
    g = LicenseGuardian(lm, mc, a)
    assert not g.authorize("P", "r", "bad-id")

def test_crypto_sign_verify():
    c = CryptoLayer()
    s = c.sign({"x": 1})
    assert CryptoLayer.verify(s)
    s.payload["x"] = 2
    assert not CryptoLayer.verify(s)

def test_defcon():
    d = DefconManager()
    assert d.state.level == DEFCON.FIVE
    d.escalate("attack", DEFCON.ONE)
    assert not d.require(True, True, True)
    d.deescalate(DEFCON.FIVE)
    assert d.require(False, False, False)
