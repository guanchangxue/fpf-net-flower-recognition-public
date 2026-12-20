from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _zero(layer: nn.Module) -> None:
    if isinstance(layer, (nn.Conv2d, nn.Linear)):
        nn.init.zeros_(layer.weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


class PetalScaleCrossFusion(nn.Module):
    """Fuse 14x14 mid-level flower evidence into the 7x7 FastViT map."""

    def __init__(self, prefix_channels: int = 192, tail_channels: int = 768, hidden: int = 32):
        super().__init__()
        self.prefix_reduce = nn.Sequential(
            nn.Conv2d(prefix_channels, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            nn.GELU(),
        )
        self.prefix_expand = nn.Conv2d(hidden, tail_channels, 1, bias=False)
        self.fusion_gate = nn.Sequential(
            nn.Conv2d(tail_channels * 2, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, tail_channels, 1),
            nn.Sigmoid(),
        )
        _zero(self.prefix_expand)
        _zero(self.fusion_gate[-2])
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, prefix: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
        if prefix.ndim != 4 or tail.ndim != 4:
            raise ValueError("Expected BCHW prefix and tail features")
        mid = self.prefix_reduce(prefix)
        mid = F.adaptive_avg_pool2d(mid, tail.shape[-2:])
        mid = self.prefix_expand(mid)
        gate = self.fusion_gate(torch.cat([tail, mid], dim=1))
        return tail + self.residual_scale * gate * mid


class FlowerStructureAppearanceGate(nn.Module):
    """Combine local structure variation and appearance statistics."""

    def __init__(self, channels: int = 768, hidden: int = 24):
        super().__init__()
        self.appearance = nn.Sequential(
            nn.Linear(channels * 2, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, channels),
        )
        self.structure = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 1),
        )
        _zero(self.appearance[-1])
        _zero(self.structure[-1])
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError("Expected BCHW tail features")
        mean = x.mean((2, 3))
        std = x.var((2, 3), unbiased=False).add(1e-6).sqrt()
        channel_gate = torch.tanh(self.appearance(torch.cat([mean, std], dim=1)))
        local = x - F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        spatial_gate = torch.sigmoid(self.structure(local.abs()))
        update = x * channel_gate.unsqueeze(-1).unsqueeze(-1) * spatial_gate
        return x + self.residual_scale * update


class FastViTFlowerSpecialized(nn.Module):
    def __init__(self, tail: nn.Module, warm_head: dict[str, torch.Tensor], variant: str):
        super().__init__()
        if variant not in {"baseline", "pscf", "fsag", "pscf_fsag"}:
            raise ValueError(variant)
        self.tail = tail
        self.pscf = (
            PetalScaleCrossFusion()
            if variant in {"pscf", "pscf_fsag"}
            else None
        )
        self.fsag = (
            FlowerStructureAppearanceGate()
            if variant in {"fsag", "pscf_fsag"}
            else None
        )
        self.head = nn.Linear(768, 3)
        self.head.load_state_dict(warm_head)

    def train(self, mode: bool = True):
        super().train(mode)
        for module in self.tail.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self

    def forward(self, prefix: torch.Tensor) -> torch.Tensor:
        tail = self.tail(prefix)
        if self.pscf is not None:
            tail = self.pscf(prefix, tail)
        if self.fsag is not None:
            tail = self.fsag(tail)
        return self.head(tail.mean((-2, -1)))
