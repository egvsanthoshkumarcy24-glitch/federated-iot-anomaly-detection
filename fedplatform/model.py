"""Autoencoder + weight (de)serialisation + local training. Anomaly score = reconstruction MSE."""
from __future__ import annotations

import base64
import io

import numpy as np
import torch

Weights = dict[str, np.ndarray]


class AE(torch.nn.Module):
    def __init__(self, dim: int, hidden: int = 32, latent: int = 8):
        super().__init__()
        self.enc = torch.nn.Sequential(torch.nn.Linear(dim, hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(hidden, latent), torch.nn.ReLU())
        self.dec = torch.nn.Sequential(torch.nn.Linear(latent, hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(hidden, dim))

    def forward(self, x):
        return self.dec(self.enc(x))


def init_weights(dim: int, hidden: int, latent: int, seed: int) -> Weights:
    torch.manual_seed(seed)
    return get_weights(AE(dim, hidden, latent))


def get_weights(model: torch.nn.Module) -> Weights:
    return {k: v.detach().cpu().numpy().astype(np.float32).copy() for k, v in model.state_dict().items()}


def build(w: Weights) -> AE:
    dim = w["enc.0.weight"].shape[1]
    hidden, latent = w["enc.0.weight"].shape[0], w["enc.2.weight"].shape[0]
    m = AE(dim, hidden, latent)
    m.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in w.items()}, strict=True)
    return m


def pack(w: Weights) -> str:
    buf = io.BytesIO()
    np.savez_compressed(buf, **w)
    return base64.b64encode(buf.getvalue()).decode()


def unpack(s: str) -> Weights:
    with np.load(io.BytesIO(base64.b64decode(s)), allow_pickle=False) as z:
        return {k: z[k].astype(np.float32) for k in z.files}


def delta(new: Weights, old: Weights) -> Weights:
    return {k: new[k] - old[k] for k in old}


def norm(w: Weights) -> float:
    return float(np.sqrt(sum(float((v.astype(np.float64) ** 2).sum()) for v in w.values())))


def train_local(global_w: Weights, x: np.ndarray, epochs: int, lr: float = 1e-3,
                batch: int = 128, mu: float = 0.0, seed: int = 0) -> tuple[Weights, float]:
    """Local training on already-scaled benign rows. mu>0 adds the FedProx proximal term."""
    torch.manual_seed(seed)
    model = build(global_w)
    anchor = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    data = torch.from_numpy(x.astype(np.float32))
    g = torch.Generator().manual_seed(seed)
    last = float("nan")
    for _ in range(epochs):
        idx = torch.randperm(len(data), generator=g)
        losses = []
        for i in range(0, len(idx), batch):
            b = data[idx[i:i + batch]]
            opt.zero_grad()
            loss = torch.mean((model(b) - b) ** 2)
            if mu > 0:
                loss = loss + 0.5 * mu * sum(((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchor))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            losses.append(float(loss.detach()))
        last = float(np.mean(losses))
    if not np.isfinite(last):
        raise RuntimeError("non-finite training loss")
    return get_weights(model), last


def scores(w: Weights, x: np.ndarray) -> np.ndarray:
    model = build(w).eval()
    t = torch.from_numpy(x.astype(np.float32))
    with torch.no_grad():
        return torch.mean((model(t) - t) ** 2, dim=1).numpy().astype(np.float64)
