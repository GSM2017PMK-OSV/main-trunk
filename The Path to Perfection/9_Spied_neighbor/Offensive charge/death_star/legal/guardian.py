"""Страж: блокирует использование без лицензии и обоюдного согласия."""
from .license import LicenseManager
from .consent import MutualConsent
from .audit import AuditLog

class LicenseGuardian:
    def __init__(self, licenses: LicenseManager,
                 consent: MutualConsent, audit: AuditLog):
        self.licenses = licenses
        self.consent = consent
        self.audit = audit

    def authorize(self, actor: str, resource: str,
                  license_id: str, consent_id: str | None = None) -> bool:
        lic = self.licenses.verify(license_id)
        if not lic["valid"]:
            self.audit.log(actor, "use", resource, license_id, False,
                           f"license: {lic['reason']}")
            return False
        if consent_id is not None and not self.consent.is_granted(consent_id):
            self.audit.log(actor, "use", resource, license_id, False,
                           "consent not granted (need BOTH approvals)")
            return False
        self.audit.log(actor, "use", resource, license_id, True, "ok")
        return True

    def require(self, actor: str, resource: str,
                license_id: str, consent_id: str | None = None) -> None:
        if not self.authorize(actor, resource, license_id, consent_id):
            raise PermissionError(
                "Использование запрещено: нужна лицензия и обоюдное согласие "
                "(Автор + Нейросеть)."
            )
