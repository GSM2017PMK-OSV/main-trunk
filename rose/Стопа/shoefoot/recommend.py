"""Движок рекомендаций.

Каждая рекомендация имеет поле source:
  "ДУБЛИКАТ (сессия)"   — тезис уже был в ответах сессии (со ссылкой на веб-источник там)
  "НОВОЕ: эвристика"    — порог/правило добавлено здесь, не подтверждено источниками сессии
  "НОВОЕ: модель"       — вывод из численных метрик этой модели
Не заменяет консультацию врача.
"""

from dataclasses import dataclass
from typing import List, Optional

from .metrics import compute_metrics
from .model import simulate
from .params import PRESETS, Params

DUP = "ДУБЛИКАТ (сессия)"
HEUR = "НОВОЕ: эвристика"
MODEL = "НОВОЕ: модель"


@dataclass
class RunnerProfile:
    sport: str = "running"  # running | training | lateral
    sessions_per_week: int = 3
    shoe_km: float = 0.0
    shoe_type: str = "running"  # running | training | court
    persistent_pain: bool = False
    bunion_or_narrow_toe_box: bool = False


@dataclass
class Recommendation:
    level: str  # info | warn | alert
    text: str
    source: str


def recommend(
    profile: RunnerProfile, current: Optional[Params] = None, candidate: Optional[Params] = None
) -> List[Recommendation]:
    out: List[Recommendation] = []

    if profile.persistent_pain:
        out.append(Recommendation("alert", "При постоянной боли обратитесь к ортопеду или подологу.", DUP))

    if profile.sport == "lateral" and profile.shoe_type == "running":
        out.append(
            Recommendation(
                "warn", "Беговая обувь рассчитана на движение вперёд и не годится для видов с боковыми движениями.", DUP
            )
        )

    if profile.sessions_per_week >= 2:
        out.append(
            Recommendation(
                "info", "При занятиях 2–3 раза в неделю и чаще нужна обувь, специфичная для вида спорта.", DUP
            )
        )

    if profile.bunion_or_narrow_toe_box:
        out.append(
            Recommendation(
                "warn",
                "Узкий носок может провоцировать или усиливать вальгусную деформацию; выбирайте свободный носок.",
                DUP,
            )
        )

    if profile.shoe_km > 600:
        out.append(
            Recommendation(
                "warn",
                f"Пробег пары {profile.shoe_km:.0f} км: проверьте упругость подошвы и фиксацию стопы. "
                "Порог ~600 км — условный ориентир, у моделей он разный.",
                HEUR,
            )
        )
    elif profile.shoe_km > 0:
        out.append(
            Recommendation(
                "info",
                "Износ подошвы и фиксации может ухудшаться раньше видимой деформации — следите за состоянием.",
                DUP,
            )
        )

    if current is not None and candidate is not None:
        mc = compute_metrics(simulate(current))
        mn = compute_metrics(simulate(candidate))
        big_change = False

        def rel(k):
            return (mn[k] - mc[k]) / mc[k] if mc[k] else 0.0

        dL = rel("loading_rate_N_s")
        if abs(dL) > 0.25:
            big_change = True
            word = "вырастет" if dL > 0 else "снизится"
            out.append(
                Recommendation(
                    "warn",
                    f"Скорость нарастания удара {word} на {abs(dL)*100:.0f}% по модели. " "Меняйте обувь постепенно.",
                    MODEL,
                )
            )
        dm = mn["mtp_muscle_torque_peak_Nm"] - mc["mtp_muscle_torque_peak_Nm"]
        if mc["mtp_muscle_torque_peak_Nm"] and abs(dm) / mc["mtp_muscle_torque_peak_Nm"] > 0.2:
            big_change = True
            where = "стопа и голеностоп будут работать меньше" if dm < 0 else "нагрузка на мышцы стопы вырастет"
            out.append(
                Recommendation("info", f"По модели {where}; нагрузка может сместиться на другие структуры.", MODEL)
            )
        dt = rel("contact_time_s")
        if abs(dt) > 0.1:
            out.append(
                Recommendation(
                    "info", f"Время контакта изменится на {dt*100:+.0f}% — возможна другая механика шага.", MODEL
                )
            )
        if candidate.k_theta / current.k_theta > 2 or current.k_theta / candidate.k_theta > 2:
            big_change = True
        if big_change:
            out.append(
                Recommendation(
                    "warn", "Смена конструкции (перепад, толщина подошвы, жёсткость) требует переходного периода.", DUP
                )
            )
            out.append(
                Recommendation(
                    "info",
                    "Пример плана: доля пробега в новой обуви 20% → 40% → 60% → 80% → 100% по неделям; "
                    "при боли — вернуться на шаг назад. Схема условная.",
                    HEUR,
                )
            )

    out.append(
        Recommendation(
            "info",
            "Обувь — не единственный фактор: риск травм зависит также от силы мышц, нагрузки и восстановления.",
            DUP,
        )
    )
    return out


def preset(name: str) -> Params:
    return PRESETS[name]
