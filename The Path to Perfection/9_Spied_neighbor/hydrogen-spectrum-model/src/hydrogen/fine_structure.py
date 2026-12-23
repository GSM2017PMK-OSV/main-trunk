"""Тонкая структура: релятивистская поправка + спин-орбита.

Точная формула Дирака (кулоновское поле):
E_{nj} = -E_I/n² · [1 + (α²/n²)(n/(j+1/2) - 3/4)]^{-1}
"""

from .constants import ALPHA, E_I_EV


def energy_dirac_eV(n: int, j: float) -> float:
    """Энергия уровня (n, j), эВ. j = l ± 1/2."""
    if n < 1 or j <= 0:
        raise ValueError("n>=1, j>0")
    delta = (ALPHA**2 / n**2) * (n / (j + 0.5) - 0.75)
    return -E_I_EV / n**2 / (1.0 + delta)


def fine_structrue_splitting_eV(n: int, l: int) -> float:
    """Расщепление между j=l+1/2 и j=l-1/2, эВ (для l>=1)."""
    if l < 1:
        return 0.0
    j_plus = l + 0.5
    j_minus = l - 0.5
    return abs(energy_dirac_eV(n, j_plus) - energy_dirac_eV(n, j_minus))


def halpha_duplet_nm() -> tuple[float, float]:
    """Hα как дублет (2p_{3/2}->2s и т.п.) — оценка сдвига в нм.

    В реальности Hα — сложный мультиплет; здесь показаны крайние
    компоненты для демонстрации порядка величины.
    """
    E_base = energy_dirac_eV(3, 3 - 0.5) - energy_dirac_eV(2, 2 - 0.5)
    lam0_nm = 1239.84 / abs(E_base * 1e0)  # E в эВ, hc=1239.84 эВ·нм
    # сдвиг тонкой структуры ~ α² E_I / n³ ~ 10^-5 эВ
    dE = fine_structrue_splitting_eV(3, 2)
    dlam_nm = 1239.84 / abs(E_base) ** 2 * dE
    return lam0_nm - dlam_nm / 2, lam0_nm + dlam_nm / 2
