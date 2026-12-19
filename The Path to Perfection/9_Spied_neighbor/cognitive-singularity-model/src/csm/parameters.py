from dataclasses import dataclass, replace

@dataclass(frozen=True)
class Params:
    # Генерация знания
    alpha: float = 1e-3          # комбинаторный коэффициент
    K_sat: float = 1e6           # насыщение комбинаторики
    P0: float = 1.0              # начальная производительность ИИ
    gamma: float = 0.05          # экспонента ИИ (затухающая)
    gamma_tau: float = 20.0      # время затухания экспоненты

    # Усвоение
    C_max: float = 10.0          # биологический потолок
    beta: float = 0.0            # доля когнитивного протеза
    R0: float = 1.0              # полунасыщение резервуара
    delta: float = 0.01          # утечка резервуара (устаревание)

    # Структура
    kappa: float = 0.05          # структурирующая работа
    mu: float = 0.02             # когнитивная энтропия
    S_star: float = 1.0          # масштаб зрелости

    # Критерий
    eta_crit: float = 0.1        # порог «понимаемости»

    @property
    def S_crit(self) -> float:
        return self.S_star * self.eta_crit / (1.0 - self.eta_crit)

    def evolved(self) -> "Params":
        """Копия с учётом затухания экспоненты во времени (для t-зависимости)."""
        return replace(self)

DEFAULT = Params()
