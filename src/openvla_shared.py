"""Shared OpenVLA-OFT pieces: action dimension and continuous action head."""

from __future__ import annotations

import torch.nn as nn

ACTION_DIM = 7  # [dx, dy, dz, drx, dry, drz, gripper]


class ContinuousActionHead(nn.Module):
    """2-layer MLP: LLM last-token hidden state -> 7-DoF Cartesian action."""

    def __init__(self, hidden_size: int, action_dim: int = ACTION_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, action_dim),
        )

    def forward(self, last_hidden: torch.Tensor) -> torch.Tensor:
        return self.net(last_hidden.float())
