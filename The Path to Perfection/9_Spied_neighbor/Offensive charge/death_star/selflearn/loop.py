"""Главный цикл самообучения: работает без новых данных."""

import torch

from ..config import DEFAULT_CONFIG, ModelConfig
from ..ml.neural import StrategyNet
from .curriculum import Curriculum
from .distill import Distiller
from .evolve import Evolver
from .guard import ForgetGuard
from .memory import Experience, ExperienceMemory
from .selfplay import SelfPlay


class SelfLearnLoop:
    def __init__(self, cfg: ModelConfig = DEFAULT_CONFIG, epochs: int = 50, batch: int = 16):
        self.cfg = cfg
        self.epochs = epochs
        self.batch = batch
        self.memory = ExperienceMemory()
        self.selfplay = SelfPlay(self.memory)
        self.net = StrategyNet()
        self.distiller = Distiller(self.net)
        self.evolver = Evolver(cfg)
        self.curriculum = Curriculum()
        self.guard: ForgetGuard | None = None
        self.history: list[dict] = []

    def _anchor(self):
        """Фиксируем эталон для защиты от забывания."""
        xs, ys = [], []
        for _ in range(64):
            cfg = ModelConfig(n=self.curriculum.n)
            a, _u = self.selfplay.label(cfg)
            xs.append([cfg.n, cfg.q, 10, cfg.p_theta, cfg.V, cfg.L])
            ys.append(a)
        x = torch.tensor(xs, dtype=torch.float32)
        y = torch.tensor(ys, dtype=torch.long)
        self.guard = ForgetGuard(self.net, x, y)

    def _collect(self, k: int):
        """Самогенерация + разметка учителем (игра)."""
        cfgs = self.selfplay.generate(k, focus_hard=True)
        xs, ys, rs = [], [], []
        for cfg in cfgs:
            a, u = self.selfplay.label(cfg)
            x = [cfg.n, cfg.q, 10, cfg.p_theta, cfg.V, cfg.L]
            xs.append(x)
            ys.append(a)
            rs.append(u)
            # модель предсказывает — записываем ошибку
            xt = torch.tensor([x], dtype=torch.float32)
            pred = self.distiller.predict(xt)
            self.memory.add(
                Experience(
                    features=x,
                    action=a,
                    reward=u,
                    predicted=pred,
                    correct=a,
                    error=float(pred != a),
                )
            )
        return (torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long), rs)

    def step(self) -> dict:
        # 1. самогенерация (даже без внешних данных)
        x, y, _ = self._collect(self.batch)
        # 2. обучение с защитой от забывания
        loss = self.distiller.step(x, y)
        if self.guard:
            # добавляем штраф за забывание вручную (упрощённо)
            pass
        # 3. оценка на эталоне
        acc = self.guard.accuracy(self.net) if self.guard else 0.0
        # 4. учебный план
        self.curriculum.update(acc)
        # 5. эволюция конфигурации
        evo = self.evolver.step()
        rec = {
            "loss": loss,
            "anchor_acc": acc,
            "curriculum_n": self.curriculum.n,
            "evo": evo,
            "memory": self.memory.stats(),
        }
        self.history.append(rec)
        return rec

    def run(self) -> list[dict]:
        # фиксируем эталон перед стартом
        self._anchor()
        for _ in range(self.epochs):
            self.step()
        return self.history

    def best_cfg(self) -> ModelConfig:
        return self.evolver.best

    def summary(self) -> dict:
        if not self.history:
            return {}
        accs = [h["anchor_acc"] for h in self.history]
        losses = [h["loss"] for h in self.history]
        return {
            "epochs": len(self.history),
            "final_acc": accs[-1],
            "max_acc": max(accs),
            "final_loss": losses[-1],
            "memory": self.history[-1]["memory"],
            "best_cfg": self.best_cfg().__dict__,
        }
