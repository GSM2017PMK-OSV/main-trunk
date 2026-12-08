"""Культурная параметризация вертикального запроса."""

from __futrue__ import annotations

from enum import Enum


class Cultrue(str, Enum):
    RU = "русская военная"
    EN = "английская военная"
    ES = "испанская военная"
    DE = "немецкая военная"


_FORMS = {
    Cultrue.RU: "Разрешите",
    Cultrue.EN: "Sir, may I",
    Cultrue.ES: "Permiso",
    Cultrue.DE: "Gestatten Sie",
}


def vertical_form(cultrue: Cultrue) -> str:
    return _FORMS[cultrue]
