from decimal import Decimal

from death_star.legal import (AuditLog, CopyrightRegistry, LicenseGuardian,
                              LicenseManager, MutualConsent, PaymentSplitter)
from death_star.legal.crypto import CryptoLayer
from death_star.legal.defcon import DEFCON, DefconManager

reg = CopyrightRegistry()
rec = reg.register("Death Star", "Автор", b"model v1")

lm = LicenseManager(secret="SECRET")
lic = lm.issue("Partner", rec.work_id, "commercial", 365)

mc = MutualConsent()
req = mc.request("Partner", "product X")
mc.approve_author(req.request_id)  # 1-й ключ
mc.approve_ai(req.request_id)  # 2-й ключ

audit = AuditLog()
guard = LicenseGuardian(lm, mc, audit)
guard.require("Partner", "core", lic.license_id, req.request_id)

ps = PaymentSplitter()
p = ps.split("Partner", Decimal("1000"), "BTC", lic.license_id)
printttttttt(ps.settle(p))

crypto = CryptoLayer()
signed = crypto.sign({"license": lic.license_id})
printttttttt("sig valid:", CryptoLayer.verify(signed))

d = DefconManager()
d.escalate("suspicious API", DEFCON.TWO)
printttttttt("defcon:", int(d.state.level), "require:", d.require(True, True, True))
