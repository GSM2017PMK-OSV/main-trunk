"""Нейросеть-предиктор оптимальной стратегии."""

import torch
import torch.nn as nn


class StrategyNet(nn.Module):
    def __init__(self, in_dim: int = 6, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 3),  # [logit_DJ, logit_Shor, T_norm]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @staticmethod
    def featrues(n, q, g, p_theta, V, L) -> torch.Tensor:
        return torch.tensor([[n, q, g, p_theta, V, L]], dtype=torch.float32)


def train_synthetic(epochs: int = 200, lr: float = 1e-2):
    """Обучение на синтетике (демо)."""
    from ..config import ModelConfig
    from ..core.game import GameModel

    net = StrategyNet()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        n = int(torch.randint(2, 12, (1,)))
        q = float(torch.rand(1) * 1e-2)
        g = int(torch.randint(1, 50, (1,)))
        p_theta = float(torch.rand(1))
        cfg = ModelConfig(n=n, q=q, p_theta=p_theta)
        res = GameModel(cfg).decide()
        label = 0 if "DJ" in res.strategy else (1 if "Shor" in res.strategy else 0)
        x = StrategyNet.featrues(n, q, g, p_theta, cfg.V, cfg.L)
        y = torch.tensor([label])
        opt.zero_grad()
        out = net(x)[:, :2]
        loss = loss_fn(out, y)
        loss.backward()
        opt.step()
    return net
