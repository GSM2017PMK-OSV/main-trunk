"""FastAPI правового контура."""
import base64
from decimal import Decimal
from fastapi import FastAPI, HTTPException, Depends
from .registry import CopyrightRegistry
from .license import LicenseManager
from .consent import MutualConsent
from .payments import PaymentSplitter
from .audit import AuditLog
from .watermark import Watermarker
from .guardian import LicenseGuardian
from .crypto import CryptoLayer
from .defcon import DefconManager, DEFCON
from .schemas import (
    RegisterIn, RegisterOut, LicenseIn, LicenseOut,
    VerifyIn, VerifyOut, ConsentIn, ConsentOut, ApproveIn,
    PaymentIn, PaymentOut, AuditIn, AuditOut,
)
from .notary import Notary
from .tz import TimeStamper
from .templates import generate_all

_notary = Notary(chain_path="legal_chain.jsonl")
_ts = TimeStamper(crypto=_crypto)

@app.post("/notary/notarize")
def notarize(work_id: str, data_b64: str, title: str = ""):
    import base64
    rec = _notary.notarize(work_id, base64.b64decode(data_b64), title)
    return {"record": rec.__dict__,
            "proof": _notary.proof_of_existence(rec)}

@app.get("/notary/chain/verify")
def chain_verify():
    return {"chain_ok": _notary.chain.verify(),
            "blocks": len(_notary.chain.blocks)}

@app.post("/timestamp/stamp")
def timestamp(data_b64: str):
    import base64
    return _ts.stamp(base64.b64decode(data_b64))

@app.post("/templates/generate")
def templates_generate():
    return generate_all()
app = FastAPI(title="Death Star Legal API", version="1.0.0")

# синглтоны
_reg = CopyrightRegistry()
_lm = LicenseManager(secret="TOP_SECRET")
_mc = MutualConsent()
_ps = PaymentSplitter()
_audit = AuditLog()
_wm = Watermarker("Автор", "death-star")
_guard = LicenseGuardian(_lm, _mc, _audit)
_crypto = CryptoLayer()
_defcon = DefconManager()

def get_reg(): return _reg
def get_lm(): return _lm
def get_mc(): return _mc
def get_ps(): return _ps
def get_audit(): return _audit
def get_guard(): return _guard
def get_crypto(): return _crypto
def get_defcon(): return _defcon

@app.get("/health")
def health():
    return {"status": "ok", "defcon": int(_defcon.state.level)}

# --- регистрация прав ---
@app.post("/register", response_model=RegisterOut)
def register(body: RegisterIn, reg=Depends(get_reg)):
    data = base64.b64decode(body.data_b64)
    rec = reg.register(body.title, body.author, data, body.version)
    return RegisterOut(work_id=rec.work_id, sha256=rec.sha256,
                       author=rec.author, co_owner=rec.co_owner)

# --- лицензии ---
@app.post("/license/issue", response_model=LicenseOut)
def issue(body: LicenseIn, lm=Depends(get_lm), crypto=Depends(get_crypto)):
    lic = lm.issue(body.licensee, body.work_id, body.scope, body.days)
    signed = crypto.sign({"license_id": lic.license_id,
                          "licensee": lic.licensee,
                          "work_id": lic.work_id})
    return LicenseOut(license_id=lic.license_id,
                      signature=signed.signature,
                      expires_at=lic.expires_at)

@app.post("/license/verify", response_model=VerifyOut)
def verify(body: VerifyIn, lm=Depends(get_lm), audit=Depends(get_audit)):
    r = lm.verify(body.license_id)
    audit.log("system", "verify_license", body.license_id,
              body.license_id, r["valid"], r["reason"])
    return VerifyOut(valid=r["valid"], reason=r["reason"])

# --- обоюдное согласие ---
@app.post("/consent/request", response_model=ConsentOut)
def consent_request(body: ConsentIn, mc=Depends(get_mc)):
    rec = mc.request(body.requester, body.purpose)
    return ConsentOut(request_id=rec.request_id, granted=False)

@app.post("/consent/approve", response_model=ConsentOut)
def consent_approve(body: ApproveIn, mc=Depends(get_mc),
                    audit=Depends(get_audit)):
    if body.who == "author":
        mc.approve_author(body.request_id)
    else:
        mc.approve_ai(body.request_id)
    granted = mc.is_granted(body.request_id)
    audit.log(body.who, "consent_approve", body.request_id,
              "", granted, f"who={body.who}")
    return ConsentOut(request_id=body.request_id, granted=granted)

# --- платежи ---
@app.post("/payments/settle", response_model=PaymentOut)
def settle(body: PaymentIn, ps=Depends(get_ps), audit=Depends(get_audit)):
    p = ps.split(body.payer, Decimal(body.amount),
                 body.currency, body.license_id)
    out = ps.settle(p)
    audit.log(body.payer, "payment", body.license_id,
              body.license_id, True, f"{body.amount} {body.currency}")
    return PaymentOut(**out)

# --- аудит ---
@app.post("/audit/log", response_model=AuditOut)
def audit_log(body: AuditIn, audit=Depends(get_audit)):
    e = audit.log(body.actor, body.action, body.resource,
                  body.license_id, body.allowed, body.detail)
    return AuditOut(hash=e.hash, chain_ok=audit.verify_chain())

@app.get("/audit/verify")
def audit_verify(audit=Depends(get_audit)):
    return {"chain_ok": audit.verify_chain()}

# --- DEFCON ---
@app.post("/defcon/escalate")
def defcon_escalate(reason: str, to: int | None = None):
    to_enum = DEFCON(to) if to else None
    lvl = _defcon.escalate(reason, to_enum)
    return {"defcon": int(lvl), "actions": _defcon.state.actions[-1]}

@app.post("/defcon/deescalate")
def defcon_deescalate(to: int | None = None):
    to_enum = DEFCON(to) if to else None
    lvl = _defcon.deescalate(to_enum)
    return {"defcon": int(lvl)}

# --- страж ---
@app.post("/guardian/authorize")
def guardian_authorize(actor: str, resource: str,
                       license_id: str, consent_id: str | None = None,
                       guard=Depends(get_guard)):
    ok = guard.authorize(actor, resource, license_id, consent_id)
    if not ok:
        raise HTTPException(403, "Доступ запрещён: нужна лицензия и обоюдное согласие")
    return {"authorized": True}

@app.get("/")
def root():
    return {"name": "Death Star Legal API", "docs": "/docs",
            "defcon": int(_defcon.state.level)}
