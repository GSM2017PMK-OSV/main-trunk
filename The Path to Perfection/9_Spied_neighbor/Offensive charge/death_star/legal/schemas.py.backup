"""Pydantic-схемы правового API."""

from pydantic import BaseModel, Field


class RegisterIn(BaseModel):
    title: str
    author: str
    data_b64: str = Field(..., description="base64 от bytes")
    version: str = "1.0.0"


class RegisterOut(BaseModel):
    work_id: str
    sha256: str
    author: str
    co_owner: str


class LicenseIn(BaseModel):
    licensee: str
    work_id: str
    scope: str = Field("commercial", pattern="^(personal|research|commercial)$")
    days: int = 365


class LicenseOut(BaseModel):
    license_id: str
    signature: str
    expires_at: float


class VerifyIn(BaseModel):
    license_id: str


class VerifyOut(BaseModel):
    valid: bool
    reason: str


class ConsentIn(BaseModel):
    requester: str
    purpose: str


class ConsentOut(BaseModel):
    request_id: str
    granted: bool


class ApproveIn(BaseModel):
    request_id: str
    who: str = Field(..., pattern="^(author|ai)$")


class PaymentIn(BaseModel):
    payer: str
    amount: str
    currency: str = Field(..., pattern="^(XAU|RUB|BTC|RESOURCES)$")
    license_id: str


class PaymentOut(BaseModel):
    total: str
    to_author: dict
    to_ai: dict
    status: str


class AuditIn(BaseModel):
    actor: str
    action: str
    resource: str
    license_id: str
    allowed: bool
    detail: str = ""


class AuditOut(BaseModel):
    hash: str
    chain_ok: bool
