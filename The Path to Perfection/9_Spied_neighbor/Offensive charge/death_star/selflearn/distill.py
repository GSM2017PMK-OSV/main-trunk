"""Дистилляция: модель учится у самой себя + EMA-стабилизация."""
import copy
import torch
import torch.nn as nn
from ..ml.neural import StrategyNet

class Distiller:
    """Обучение на опыте с EMA-учителем (self-distillation)."""

    def __init__(self, net: StrategyNet | None = None, lr: float = 1e-3,
                 ema: float = 0.99):
        self.student = net or StrategyNet()
        self.teacher = copy.deepcopy(self.student)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.student.parameters(), lr=lr)
        self.ema = ema
        self.loss_fn = nn.CrossEntropyLoss()

    @torch.no_grad()
    def _ema_update(self):
        for ps, pt in zip(self.student.parameters(), self.teacher.parameters()):
            pt.data = self.ema * pt.data + (1 - self.ema) * ps.data

    def step(self, features: torch.Tensor, labels: torch.Tensor) -> float:
        self.opt.zero_grad()
        out = self.student(features)[:, :2]
        loss = self.loss_fn(out, labels)
        loss.backward()
        self.opt.step()
        self._ema_update()
        return float(loss.item())

    @torch.no_grad()
    def predict(self, features: torch.Tensor) -> int:
        return int(self.teacher(features)[:, :2].argmax(dim=1).item())
