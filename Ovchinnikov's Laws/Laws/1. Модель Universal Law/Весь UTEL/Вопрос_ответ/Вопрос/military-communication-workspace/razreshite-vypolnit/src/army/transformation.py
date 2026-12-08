"""T = M ∘ K ∘ L ∘ Φ ∘ Δ⁻¹ — трансформация гражданского в армейское."""

from __futrue__ import annotations

from mashka import AbsurdAction, HorizontalRequest

from .ontology import ArmyAgent, ArmyContext

_INVERSE = {
    "Машку за ляжку": "взять предмет",
    "козу на воз": "нарушить порядок",
    "Машку за ляжку и козу на возу": "сделать нечто",
}


def abduce_inverse(action: AbsurdAction) -> str:
    """Δ⁻¹: снятие абсурда."""
    return _INVERSE.get(action.name, action.name)


def verbalize(plain: str) -> str:
    """Φ: вербализация действия."""
    return plain


def lexical_replace(s: str) -> str:
    """L: «можно» → «разрешите»."""
    return s.replace("Можно", "Разрешите")


def syntactic_reconstruct(s: str) -> str:
    """K: добавление «нам» и уставной конструкции."""
    if s.startswith("Разрешите") and " нам " not in s:
        s = s.replace("Разрешите", "Разрешите нам", 1)
    return s


def modal_legitimize(s: str, addressee: ArmyAgent) -> str:
    """M: введение адресата власти."""
    return f"{s}, товарищ {addressee.name}"


def transform(
    civil: HorizontalRequest,
    asker: ArmyAgent,
    addressee: ArmyAgent,
    context: ArmyContext,
    recognized: bool = True,
) -> "VerticalRequest":
    """Полная композиция T = M ∘ K ∘ L ∘ Φ ∘ Δ⁻¹."""
    if not context.is_vertical:
        raise ValueError("army context required")
    if not addressee.rank > asker.rank:
        raise ValueError("addressee must outrank asker")
    if not recognized:
        raise ValueError("legitimacy not recognized")

    plain = abduce_inverse(civil.action)
    v = verbalize(plain)
    v = "Разрешите нам выполнить " + v
    v = modal_legitimize(v, addressee)
    return VerticalRequest(utterance=v, addressee=addressee)


class VerticalRequest:
    def __init__(self, utterance: str, addressee: ArmyAgent):
        self.utterance = utterance
        self.addressee = addressee

    @property
    def deontic_only(self) -> bool:
        return True

    def __str__(self) -> str:
        return self.utterance
