"""CNN and MLP networks, fixed-step Adam training, inference, and npz weights."""
import os
import tempfile
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NET_KINDS = ("cnn", "mlp")
DEFAULT_STEPS = 2000
DEFAULT_BATCH_SIZE = 256
DEFAULT_LR = 1e-3


class CNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.flatten(1)
        return F.relu(self.fc1(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.features(x))


class MLP(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, num_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return F.relu(self.fc2(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(self.features(x))


def make_net(
    kind: str,
    num_classes: int = 10,
    seed: int = 0,
    device: torch.device = None,
) -> nn.Module:
    torch.manual_seed(seed)
    if kind == "cnn":
        net = CNN(num_classes=num_classes)
    elif kind == "mlp":
        net = MLP(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown net kind: {kind}")
    if device is not None:
        net = net.to(device)
    return net
