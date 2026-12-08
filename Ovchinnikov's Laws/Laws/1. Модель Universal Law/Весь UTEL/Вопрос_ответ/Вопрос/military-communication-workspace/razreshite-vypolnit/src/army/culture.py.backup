"""Культурная параметризация вертикального запроса."""

from __future__ import annotations

from enum import Enum


class Culture(str, Enum):
    RU = "русская военная"
    EN = "английская военная"
    ES = "испанская военная"
    DE = "немецкая военная"


_FORMS = {
    Culture.RU: "Разрешите",
    Culture.EN: "Sir, may I",
    Culture.ES: "Permiso",
    Culture.DE: "Gestatten Sie",
}


def vertical_form(culture: Culture) -> str:
    return _FORMS[culture]
