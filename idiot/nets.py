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


def train_net(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    seed: int = 0,
) -> nn.Module:
    """Train model with Adam for a fixed number of steps using uint8 GPU data."""
    device = x_train.device
    model.to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    n = int(x_train.shape[0])
    eff_batch = min(batch_size, n)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 1000)

    perm = torch.randperm(n, generator=gen).to(device)
    pos = 0

    for _ in range(steps):
        if pos + eff_batch > n:
            perm = torch.randperm(n, generator=gen).to(device)
            pos = 0
        idx = perm[pos : pos + eff_batch]
        pos += eff_batch

        xb = x_train[idx].float().div_(255.0)
        yb = y_train[idx]
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xb), yb)
        loss.backward()
        opt.step()

    model.eval()
    return model


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    x_u8: torch.Tensor,
    batch_size: int = 512,
) -> torch.Tensor:
    model.eval()
    n = int(x_u8.shape[0])
    outs = []
    for i in range(0, n, batch_size):
        xb = x_u8[i : i + batch_size].float().div_(255.0)
        outs.append(model(xb).cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def predict_logits_and_features(
    model: nn.Module,
    x_u8: torch.Tensor,
    batch_size: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    n = int(x_u8.shape[0])
    logits_list = []
    feats_list = []
    head = model.fc2 if isinstance(model, CNN) else model.fc3
    for i in range(0, n, batch_size):
        xb = x_u8[i : i + batch_size].float().div_(255.0)
        h = model.features(xb)
        logits_list.append(head(h).cpu())
        feats_list.append(h.cpu())
    return torch.cat(logits_list, dim=0), torch.cat(feats_list, dim=0)


def save_weights_npz(model: nn.Module, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def load_weights_npz(model: nn.Module, path: Path, device: torch.device = None) -> nn.Module:
    with np.load(path) as z:
        state = {k: torch.from_numpy(z[k]) for k in z.files}
    model.load_state_dict(state)
    if device is not None:
        model.to(device)
    model.eval()
    return model
