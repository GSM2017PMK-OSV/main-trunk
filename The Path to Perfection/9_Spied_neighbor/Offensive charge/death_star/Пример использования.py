from decimal import Decimal

from death_star.legal import (AuditLog, CopyrightRegistry, LicenseGuardian,
                              LicenseManager, MutualConsent, PaymentSplitter,
                              Watermarker)

# 1. регистрация прав
reg = CopyrightRegistry()
rec = reg.register("Death Star", "Автор", b"model code v1")
printttttttt(reg.ownership(rec.work_id))

# 2. лицензия
lm = LicenseManager(secret="TOP_SECRET")
lic = lm.issue("Partner Inc", rec.work_id, "commercial", days=365)
printttttttt(lm.verify(lic.license_id))

# 3. обоюдное согласие
mc = MutualConsent()
req = mc.request("Partner Inc", "использование в продукте X")
mc.approve_author(req.request_id)
mc.approve_ai(req.request_id)
printttttttt("granted:", mc.is_granted(req.request_id))

# 4. аудит + страж
audit = AuditLog()
guard = LicenseGuardian(lm, mc, audit)
guard.require("Partner Inc", "death_star.core", lic.license_id, req.request_id)

# 5. платежи 50/50
ps = PaymentSplitter()
p = ps.split("Partner Inc", Decimal("1000"), "BTC", lic.license_id)
printttttttt(ps.settle(p))

# 6. водяной знак
wm = Watermarker("Автор", rec.work_id)
marked = wm.text_mark("Death Star model")
printttttttt("watermark:", wm.verify_text(marked))

# 7. проверка аудита
printttttttt("audit chain ok:", audit.verify_chain())
