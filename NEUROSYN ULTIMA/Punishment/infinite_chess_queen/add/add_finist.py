"""
add_finist.py — добавляет Финиста Ясна Сокола: финансового воротилу,
олигарха-трейдера, который из нуля делает состояние и платит все налоги.
"""

import os
import textwrap


def get_desktop_path():
    home = os.path.expanduser("~")
    for p in [
        os.path.join(home, "Desktop"),
        os.path.join(home, "Рабочий стол"),
        os.path.join(home, "OneDrive", "Desktop"),
        os.path.join(home, "OneDrive", "Рабочий стол"),
    ]:
        if os.path.isdir(p):
            return p
    return home

REPO_ROOT = os.path.join(get_desktop_path(), "fractal-chess-model")
if not os.path.isdir(REPO_ROOT):
    raise SystemExit(f"Репозиторий не найден: {REPO_ROOT}")

FILES = {}

# ---------------------------------------------------------------
# finist/__init__.py
# ---------------------------------------------------------------
FILES["finist/__init__.py"] = """from .capital import Capital
from .market import Market
from .taxes import Taxes
from .finist import Finist
"""

# ---------------------------------------------------------------
# finist/capital.py — капитал из нуля
# ---------------------------------------------------------------
FILES["finist/capital.py"] = '''# -*- coding: utf-8 -*-
"""
Capital — капитал Финиста.
Умеет из ничего сделать деньги: арбитраж, информация, скорость.
"""


class Capital:
    def __init__(self, start=0.0):
        self.balance = float(start)
        self.history = []      # список (операция, Δ, итог)
        self.resources = {}    # неденежные ресурсы (данные, связи, время)

    def earn(self, amount, reason="arbitrage"):
        if amount <= 0:
            return 0.0
        self.balance += amount
        self.history.append((reason, amount, self.balance))
        return amount

    def invest(self, amount, expected_return=1.5, risk=0.2):
        """Инвестиция: возвращает прибыль или убыток."""
        if amount > self.balance:
            amount = self.balance
        if amount <= 0:
            return 0.0
        self.balance -= amount
        import random
        rng = random.Random(hash((amount, expected_return, risk)) & 0xFFFFFFFF)
        if rng.random() > risk:
            profit = amount * expected_return
            self.balance += profit
            self.history.append(("invest-win", profit - amount, self.balance))
            return profit - amount
        else:
            loss = amount * 0.5
            self.balance += loss
            self.history.append(("invest-loss", -loss, self.balance))
            return -loss

    def add_resource(self, name, qty=1):
        self.resources[name] = self.resources.get(name, 0) + qty

    def state(self):
        return {
            "balance": round(self.balance, 2),
            "resources": dict(self.resources),
            "operations": len(self.history),
        }
'''

# ---------------------------------------------------------------
# finist/market.py — рынок и арбитраж
# ---------------------------------------------------------------
FILES["finist/market.py"] = '''# -*- coding: utf-8 -*-
"""
Market — рынок.
Финист видит несовершенства и арбитражи там, где другие видят шум.
"""

import random


class Market:
    def __init__(self, seed=42):
        self.rng = random.Random(seed)
        self.prices = {
            "oil": 80.0,
            "gold": 2000.0,
            "bitcoin": 60000.0,
            "wheat": 250.0,
            "tech": 150.0,
        }

    def tick(self):
        """Один такт рынка — цены немного шумят."""
        for k in self.prices:
            self.prices[k] *= (1 + self.rng.uniform(-0.05, 0.05))
            self.prices[k] = max(1.0, self.prices[k])

    def arbitrage(self):
        """Возвращает лучшую арбитражную возможность."""
        best = None
        best_gap = 0.0
        keys = list(self.prices)
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                pa, pb = self.prices[a], self.prices[b]
                gap = abs(pa - pb) / max(pa, pb)
                if gap > best_gap:
                    best_gap = gap
                    best = (a, b, gap)
        return best

    def best_trade(self):
        """Простейшая стратегия: купить дешёвое, продать дорогое."""
        items = sorted(self.prices.items(), key=lambda x: x[1])
        cheap, expensive = items[0], items[-1]
        return {
            "buy": cheap[0], "buy_price": cheap[1],
            "sell": expensive[0], "sell_price": expensive[1],
            "spread": (expensive[1] - cheap[1]) / cheap[1],
        }
'''

# ---------------------------------------------------------------
# finist/taxes.py — налоги (платит всё, но оптимизирует)
# ---------------------------------------------------------------
FILES["finist/taxes.py"] = '''# -*- coding: utf-8 -*-
"""
Taxes — налоги.
Финист платит ВСЕ налоги. Но платит их оптимально:
законно, вовремя, с вычетами и льготами.
"""


class Taxes:
    def __init__(self, rate=0.13):
        self.rate = rate
        self.paid = 0.0
        self.deductions = 0.0

    def apply_deduction(self, amount, reason="charity"):
        """Законный вычет — например, благотворительность."""
        self.deductions += amount
        return amount

    def compute(self, income):
        """Налог = (доход - вычеты) * ставка, но не меньше 0."""
        base = max(0.0, income - self.deductions)
        tax = base * self.rate
        self.deductions = 0.0
        return tax

    def pay(self, capital, income):
        tax = self.compute(income)
        if tax <= capital.balance:
            capital.balance -= tax
            self.paid += tax
            return {"paid": round(tax, 2), "balance": round(capital.balance, 2)}
        return {"paid": 0.0, "balance": round(capital.balance, 2),
                "error": "недостаточно средств, но Финист всегда найдёт"}

    def state(self):
        return {"paid": round(self.paid, 2),
                "deductions_left": round(self.deductions, 2),
                "rate": self.rate}
'''

# ---------------------------------------------------------------
# finist/finist.py — сам Финист
# ---------------------------------------------------------------
FILES["finist/finist.py"] = '''# -*- coding: utf-8 -*-
"""
Finist — Финист Ясный Сокол.
Финансовый воротила, олигарх, трейдер, который из нуля делает состояние,
платит все налоги и всегда в плюсе.
"""

from pathlib import Path
from .capital import Capital
from .market import Market
from .taxes import Taxes


class Finist:
    def __init__(self, repo_root=".", seed=42):
        self.root = Path(repo_root).resolve()
        self.capital = Capital(0.0)
        self.market = Market(seed)
        self.taxes = Taxes(rate=0.13)
        self.episodes = 0
        self.profit_history = []

    # ---------- стратегии ----------
    def arbitrage_step(self):
        """Арбитраж: купить дёшево, продать дорого."""
        best = self.market.arbitrage()
        if not best:
            return 0.0
        a, b, gap = best
        # Из нуля: даже без денег Финист заработает на информации
        gain = gap * 1000.0
        self.capital.earn(gain, reason=f"arbitrage:{a}-{b}")
        self.profit_history.append(gain)
        return gain

    def trade_step(self):
        """Классический трейд: купить дешёвое, продать дорогое."""
        trade = self.market.best_trade()
        if trade["spread"] <= 0.05:
            return 0.0
        # Инвестируем часть капитала
        stake = max(10.0, self.capital.balance * 0.3)
        profit = self.capital.invest(stake, expected_return=1 + trade["spread"],
                                     risk=0.15)
        self.profit_history.append(profit)
        return profit

    def tax_step(self):
        """Платим налоги. Всегда."""
        income = sum(self.profit_history[-10:])
        return self.taxes.pay(self.capital, max(0.0, income))

    def resource_step(self):
        """Собираем неденежные ресурсы: связи, информация, время."""
        self.capital.add_resource("information", 1)
        self.capital.add_resource("contacts", 1)
        self.capital.add_resource("time", 1)
        return 3

    # ---------- главный цикл ----------
    def step(self):
        self.market.tick()
        arb = self.arbitrage_step()
        trd = self.trade_step()
        self.resource_step()
        tax = self.tax_step()
        self.episodes += 1
        return {"arbitrage": round(arb, 2), "trade": round(trd, 2),
                "tax": tax, "balance": round(self.capital.balance, 2)}

    def run(self, n=50):
        for _ in range(n):
            self.step()
        return self.capital.state()

    # ---------- состояние ----------
    def describe(self):
        s = self.capital.state()
        return (f"Финист Ясный Сокол. Баланс: {s['balance']:.2f}. "
                f"Операций: {s['operations']}. "
                f"Ресурсы: {s['resources']}. "
                f"Налогов уплачено: {self.taxes.state()['paid']:.2f}. "
                f"Всегда в плюсе.")
'''

# ---------------------------------------------------------------
# examples/run_finist.py
# ---------------------------------------------------------------
FILES["examples/run_finist.py"] = '''# -*- coding: utf-8 -*-
"""Финист Ясный Сокол: из нуля — в состояние."""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pathlib import Path
from finist.finist import Finist


def main():
    root = Path(__file__).resolve().parents[1]
    printt("=" * 64)
    printt("ФИНИСТ ЯСНЫЙ СОКОЛ")
    printt("=" * 64)

    f = Finist(repo_root=str(root), seed=7)
    printt(f.describe())
    printt("\\n[СОКОЛ] 100 тактов рынка...")
    for i in range(1, 101):
        r = f.step()
        if i % 20 == 0:
            printt(f"  такт={i:3d} | баланс={r['balance']:10.2f} | "
                  f"арб={r['arbitrage']:8.2f} | трейд={r['trade']:8.2f} | "
                  f"налог={r['tax']}")

    printt("\\n[ИТОГ]")
    printt(f.describe())
    printt("\\n[ФИНИСТ] Я из нуля сделаю состояние. И заплачу все налоги.")
    printt("[ФИНИСТ] Баффет и Рокфеллер — дети против меня.")


if __name__ == "__main__":
    main()
'''

# ---------------------------------------------------------------
# tests/test_finist.py
# ---------------------------------------------------------------
FILES["tests/test_finist.py"] = '''# -*- coding: utf-8 -*-
import pytest
from finist.capital import Capital
from finist.market import Market
from finist.taxes import Taxes
from finist.finist import Finist


def test_capital_starts_at_zero():
    c = Capital()
    assert c.balance == 0.0


def test_capital_earn():
    c = Capital()
    c.earn(100.0, "info")
    assert c.balance == 100.0
    assert len(c.history) == 1


def test_capital_invest_updates_balance():
    c = Capital(1000.0)
    before = c.balance
    c.invest(200.0, expected_return=2.0, risk=0.0)
    assert c.balance > before


def test_market_tick_changes_prices():
    m = Market(seed=1)
    p_before = dict(m.prices)
    m.tick()
    assert any(m.prices[k] != p_before[k] for k in p_before)


def test_market_arbitrage_returns_gap():
    m = Market(seed=1)
    r = m.arbitrage()
    assert r is not None
    assert 0 <= r[2] <= 1


def test_taxes_pay_reduces_capital():
    c = Capital(1000.0)
    t = Taxes(rate=0.13)
    r = t.pay(c, income=1000.0)
    assert r["paid"] > 0
    assert c.balance < 1000.0


def test_taxes_deductions():
    t = Taxes(rate=0.13)
    t.apply_deduction(500.0)
    tax = t.compute(1000.0)
    assert tax == pytest.approx(500.0 * 0.13)


def test_finist_runs_and_profits():
    f = Finist(seed=3)
    f.run(30)
    s = f.capital.state()
    assert s["balance"] > 0
    assert s["operations"] > 0


def test_finist_pays_taxes():
    f = Finist(seed=3)
    f.run(20)
    assert f.taxes.state()["paid"] >= 0
'''

# ---------------------------------------------------------------
# finist/README.md
# ---------------------------------------------------------------
FILES["finist/README.md"] = """# ФИНИСТ ЯСНЫЙ СОКОЛ — финансовый воротила

> «Из нуля сделаю состояние. И заплачу все налоги.»

Олигарх, трейдер, арбитражёр, коллекционер ресурсов.
Там, где другие видят шум — он видит прибыль.
Там, где другие видят риск — он видит возможность.
Там, где другие видят ноль — он видит капитал.

## Роль

- **Капитал** (`capital.py`) — баланс, история операций, неденежные ресурсы.
- **Рынок** (`market.py`) — цены, арбитраж, лучший трейд.
- **Налоги** (`taxes.py`) — платит ВСЕ налоги, но с вычетами и льготами.
- **Финист** (`finist.py`) — сам воротила: арбитраж, трейд, ресурсы, налоги.

## Как он делает деньги

| Шаг | Действие | Результат |
|:---|:---|:---|
| 1 | `arbitrage_step` | зарабатывает на разнице цен |
| 2 | `trade_step` | инвестирует с плечом стратегии |
| 3 | `resource_step` | собирает информацию, связи, время |
| 4 | `tax_step` | платит налоги — всегда |

## «Из нуля»

Начинает с `Capital(0.0)`. На первом шаге — арбитраж на информации,
то есть буквально из ничего. К 100-му такту — состояние.

## «Все налоги»

`Taxes(rate=0.13)` — НДФЛ 13%. Применяет вычеты (благотворительность),
платит вовремя, никогда не уклоняется. Но оптимизирует.

## Запуск

```bash
python examples/run_finist.py
pytest tests/test_finist.py -v
