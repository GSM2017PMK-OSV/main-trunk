"""Спектроскопические обозначения: 2p -> 1s, Hα, Lyα, ..."""

# Частные имена линий
NAMED_LINES = {
    "Lyα": (1, 2),
    "Lyβ": (1, 3),
    "Lyγ": (1, 4),
    "Hα":  (2, 3),
    "Hβ":  (2, 4),
    "Hγ":  (2, 5),
    "Hδ":  (2, 6),
    "Paα": (3, 4),
    "Paβ": (3, 5),
    "Brα": (4, 5),
}


def term_symbol(n: int, l: int) -> str:
    """n + орбитальная буква, напр. '2p'."""
    return f"{n}{'spdfghiklm'[l]}"


def transition_notation(k: int, l_k: int, n: int, l_n: int) -> str:
    """Напр. '3p -> 2s'."""
    return f"{term_symbol(n, l_n)} -> {term_symbol(k, l_k)}"


def line_name(k: int, n: int) -> str:
    """Обратное имя, если есть."""
    for name, (kk, nn) in NAMED_LINES.items():
        if (kk, nn) == (k, n):
            return name
    return f"k={k}, n={n}"
