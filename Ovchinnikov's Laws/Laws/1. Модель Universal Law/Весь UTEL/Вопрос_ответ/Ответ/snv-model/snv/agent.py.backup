"""Интерфейс для AI-агента: функции-инструменты с JSON-входом и выходом."""

import json

import numpy as np
import pandas as pd

from . import fit as _fit
from .features import Char, features
from .model import (Params, difficulty, interval, is_feasible, sensitivity,
                    time_needed)


class SNVTool:
    def __init__(self, params: Params | None = None):
        self.params = params or Params()
        self.log: list[dict] = []

    def assess(
        self, char: str, S: int, K: int, U: int, F: float = 0.0, M: float = 0.5, budget_days: float = 60, n_rep: int = 5
    ) -> dict:
        c = Char(char, S, K, U, F, M)
        D = difficulty(features(c), self.params)
        return {
            "char": char,
            "D": round(D, 4),
            "intervals_days": [round(interval(D, n, self.params), 2) for n in range(1, n_rep + 1)],
            "T_need_days": round(time_needed(D, self.params, n_rep), 2),
            "feasible": is_feasible(D, self.params, budget_days, n_rep),
            "sensitivity": {k: round(v, 4) for k, v in sensitivity(K, self.params).items()},
        }

    def record(self, rec: dict) -> None:
        """Добавить результат проверки: char,S,K,U,F,M,n,t,E."""
        self.log.append(rec)

    def refit(self, min_records: int = 200) -> dict:
        if len(self.log) < min_records:
            return {"updated": False, "reason": f"нужно >= {min_records} записей, есть {len(self.log)}"}
        df = pd.DataFrame(self.log)
        n = len(df)
        cut = int(n * 0.8)
        tr, te = df.iloc[:cut], df.iloc[cut:]
        res = _fit.fit(tr)
        new_ll, old_ll = _fit.logloss(res.x, te), _fit.logloss(np.concatenate([self.params.w, _fit.PRIOR]), te)
        if new_ll < old_ll:
            w = res.x[:5]
            self.params = Params(
                w=w,
                lam0=float(np.exp(res.x[5])),
                alpha=float(np.exp(res.x[6])),
                delta=float(1 / (1 + np.exp(-res.x[7]))),
                a_p=self.params.a_p,
            )
            return {"updated": True, "logloss_old": old_ll, "logloss_new": new_ll}
        return {"updated": False, "reason": "качество не улучшилось", "logloss_old": old_ll, "logloss_new": new_ll}

    @staticmethod
    def schema() -> list[dict]:
        """Описание инструмента для function calling."""
        return [
            {
                "name": "snv_assess",
                "description": "Оценить сложность иероглифа и расписание повторов",
                "parameters": {
                    "type": "object",
                    "required": ["char", "S", "K", "U"],
                    "properties": {
                        "char": {"type": "string"},
                        "S": {"type": "integer"},
                        "K": {"type": "integer"},
                        "U": {"type": "integer"},
                        "F": {"type": "number"},
                        "M": {"type": "number"},
                        "budget_days": {"type": "number"},
                    },
                },
            }
        ]

    def call(self, name: str, arguments: str | dict) -> str:
        args = json.loads(arguments) if isinstance(arguments, str) else arguments
        if name != "snv_assess":
            raise ValueError(f"Неизвестный инструмент: {name}")
        return json.dumps(self.assess(**args), ensure_ascii=False)
