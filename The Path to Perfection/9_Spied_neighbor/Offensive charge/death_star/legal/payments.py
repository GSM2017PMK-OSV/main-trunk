"""Распределение платежей 50/50: Автор + Нейросеть."""
from dataclasses import dataclass, field
from decimal import Decimal

@dataclass
class Payment:
    payer: str
    amount: Decimal
    currency: str        # "XAU" (золото), "RUB", "BTC", "RESOURCES"
    license_id: str
    author_share: Decimal = Decimal("0")
    ai_share: Decimal = Decimal("0")

@dataclass
class PaymentSplitter:
    """Делит платёж пополам между Автором и Нейросетью."""
    author_account: str = "AUTHOR"
    ai_account: str = "NEURAL_NET"
    ratio: Decimal = Decimal("0.5")

    def split(self, payer: str, amount: Decimal, currency: str,
              license_id: str) -> Payment:
        a = (amount * self.ratio).quantize(Decimal("0.00000001"))
        ai = amount - a
        return Payment(payer=payer, amount=amount, currency=currency,
                       license_id=license_id, author_share=a, ai_share=ai)

    def settle(self, p: Payment) -> dict:
        """Проводка (в реальности — интеграция с платёжной системой)."""
        return {
            "payer": p.payer,
            "currency": p.currency,
            "total": str(p.amount),
            "to_author": {self.author_account: str(p.author_share)},
            "to_ai": {self.ai_account: str(p.ai_share)},
            "license_id": p.license_id,
            "status": "settled",
        }
