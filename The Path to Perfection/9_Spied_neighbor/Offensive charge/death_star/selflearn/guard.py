"""Защита от забывания: якорь на эталонные примеры."""

import copy

import torch

from ..ml.neural import StrategyNet


class ForgetGuard:
    """Elastic anchor: не даём весам уйти от эталона."""

    def __init__(
        self, net: StrategyNet, anchor_batch: torch.Tensor, anchor_labels: torch.Tensor, strength: float = 0.1
    ):
        self.anchor_net = copy.deepcopy(net)
        for p in self.anchor_net.parameters():
            p.requires_grad_(False)
        self.x = anchor_batch
        self.y = anchor_labels
        self.strength = strength

    def penalty(self, net: StrategyNet) -> torch.Tensor:
        with torch.no_grad():
            ref = self.anchor_net(self.x)[:, :2]
        cur = net(self.x)[:, :2]
        return self.strength * torch.mean((cur - ref) ** 2)

    def accuracy(self, net: StrategyNet) -> float:
        with torch.no_grad():
            pred = net(self.x)[:, :2].argmax(dim=1)
        return float((pred == self.y).float().mean().item())
