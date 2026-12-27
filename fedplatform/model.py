"""Autoencoder + weight (de)serialisation + training. Anomaly score = reconstruction MSE.

Architecture is configurable (hidden layer widths, latent size) and is inferred back from the weights, so a
company only needs the weight file. Training supports denoising (Gaussian input noise), weight decay and the
FedProx proximal term.
"""
from __future__ import annotations

import base64
import io

import numpy as np
import torch

Weights = dict[str, np.ndarray]


class AE(torch.nn.Module):
    def __init__(self, dim: int, hidden: list[int] | int = 32, latent: int = 8):
        super().__init__()
        hidden = [hidden] if isinstance(hidden, int) else list(hidden)
        enc, d = [], dim
        for h in hidden:
            enc += [torch.nn.Linear(d, h), torch.nn.ReLU()]
            d = h
        enc.append(torch.nn.Linear(d, latent))
        dec, d = [], latent
        for h in reversed(hidden):
            dec += [torch.nn.Linear(d, h), torch.nn.ReLU()]
            d = h
        dec.append(torch.nn.Linear(d, dim))
        self.enc, self.dec = torch.nn.Sequential(*enc), torch.nn.Sequential(*dec)

    def forward(self, x):
        return self.dec(self.enc(x))


def arch_of(w: Weights) -> tuple[int, list[int], int]:
    """(input dim, hidden widths, latent) recovered from the weight shapes."""
    idx = sorted(int(k.split(".")[1]) for k in w if k.startswith("enc.") and k.endswith(".weight"))
    shapes = [w[f"enc.{i}.weight"].shape for i in idx]
    return shapes[0][1], [s[0] for s in shapes[:-1]], shapes[-1][0]


def describe(w: Weights) -> str:
    dim, hidden, latent = arch_of(w)
    return "-".join(map(str, [dim, *hidden, latent, *reversed(hidden), dim]))


def init_weights(dim: int, hidden: list[int] | int, latent: int, seed: int) -> Weights:
    torch.manual_seed(seed)
    return get_weights(AE(dim, hidden, latent))


def get_weights(model: torch.nn.Module) -> Weights:
    return {k: v.detach().cpu().numpy().astype(np.float32).copy() for k, v in model.state_dict().items()}


def build(w: Weights) -> AE:
    dim, hidden, latent = arch_of(w)
    m = AE(dim, hidden, latent)
    m.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in w.items()}, strict=True)
    return m


def n_params(w: Weights) -> int:
    return int(sum(v.size for v in w.values()))


def pack(w: Weights) -> str:
    buf = io.BytesIO()
    np.savez_compressed(buf, **w)
    return base64.b64encode(buf.getvalue()).decode()


def unpack(s: str) -> Weights:
    with np.load(io.BytesIO(base64.b64decode(s)), allow_pickle=False) as z:
        return {k: z[k].astype(np.float32) for k in z.files}


def delta(new: Weights, old: Weights) -> Weights:
    return {k: new[k] - old[k] for k in old}


def shared_part(w: Weights, private: str | None) -> Weights:
    """The weights a company may send: everything except the layers whose name starts with `private` (e.g. "dec.")."""
    return {k: v for k, v in w.items() if not (private and k.startswith(private))}


def norm(w: Weights) -> float:
    return float(np.sqrt(sum(float((v.astype(np.float64) ** 2).sum()) for v in w.values())))


class Scaler:
    """Standardiser fitted on the owner's own TRAINING normals only; values clipped to +-clip after scaling."""

    def __init__(self, x: np.ndarray, clip: float = 10.0):
        x = x.astype(np.float64)
        self.mu = x.mean(0)
        sd = x.std(0)
        self.sd = np.where(sd > 1e-8, sd, 1.0)
        self.clip = clip

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x.astype(np.float64) - self.mu) / self.sd, -self.clip, self.clip).astype(np.float32)


def _epoch(model, opt, data, g, batch, noise, mu, anchor):
    idx = torch.randperm(len(data), generator=g)
    losses = []
    model.train()
    for i in range(0, len(idx), batch):
        b = data[idx[i:i + batch]]
        inp = b + noise * torch.randn(b.shape, generator=g) if noise > 0 else b
        opt.zero_grad()
        loss = torch.mean((model(inp) - b) ** 2)
        if mu > 0:
            loss = loss + 0.5 * mu * sum(((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchor))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


def train_local(global_w: Weights, x: np.ndarray, epochs: int, lr: float = 1e-3, batch: int = 256,
                mu: float = 0.0, seed: int = 0, anchor: Weights | None = None, progress=None,
                noise: float = 0.0, weight_decay: float = 0.0) -> tuple[Weights, float]:
    """Fixed-budget training on already-scaled normal rows (one federation round of local work).
    mu > 0 adds the FedProx term towards `anchor` (default: the starting weights)."""
    torch.manual_seed(seed)
    model = build(global_w)
    ref = build(anchor) if anchor is not None else model
    anchor_p = [p.detach().clone() for p in ref.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    data = torch.from_numpy(x.astype(np.float32))
    g = torch.Generator().manual_seed(seed)
    last = float("nan")
    for e in range(epochs):
        last = _epoch(model, opt, data, g, batch, noise, mu, anchor_p)
        if progress:
            progress(e + 1, last)
    if not np.isfinite(last):
        raise RuntimeError("non-finite training loss")
    return get_weights(model), last


def train_centralized(w: Weights, x_tr: np.ndarray, x_va: np.ndarray, max_epochs: int = 80, lr: float = 1e-3,
                      batch: int = 256, patience: int = 8, seed: int = 0, noise: float = 0.0,
                      weight_decay: float = 0.0, monitor=None) -> tuple[Weights, dict]:
    """Training with early stopping on (clean) validation reconstruction loss; returns the best weights + curves.
    `monitor(weights) -> float` is called after each epoch and recorded (diagnostics only, never for stopping)."""
    torch.manual_seed(seed)
    model = build(w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    data, val = torch.from_numpy(x_tr.astype(np.float32)), torch.from_numpy(x_va.astype(np.float32))
    g = torch.Generator().manual_seed(seed)
    hist = {"train_loss": [], "val_loss": [], "monitor": []}
    best, best_w, bad = float("inf"), get_weights(model), 0
    for _ in range(max_epochs):
        tl = _epoch(model, opt, data, g, batch, noise, 0.0, None)
        model.eval()
        with torch.no_grad():
            vl = float(torch.mean((model(val) - val) ** 2))
        hist["train_loss"].append(tl)
        hist["val_loss"].append(vl)
        if monitor:
            hist["monitor"].append(float(monitor(get_weights(model))))
        if vl < best - 1e-5:
            best, best_w, bad = vl, get_weights(model), 0
        else:
            bad += 1
            if bad >= patience:
                break
    hist["best_epoch"] = int(np.argmin(hist["val_loss"])) + 1
    hist["best_val_loss"] = best
    return best_w, hist


def scores(w: Weights, x: np.ndarray, chunk: int = 65536) -> np.ndarray:
    model = build(w).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            t = torch.from_numpy(x[i:i + chunk].astype(np.float32))
            out.append(torch.mean((model(t) - t) ** 2, dim=1).numpy())
    return np.concatenate(out).astype(np.float64) if out else np.zeros(0)


# ---- anomaly score -----------------------------------------------------------------------------------------------
# score = reconstruction error / its median on normal data  +  latent distance / its median on normal data,
# latent distance = mean squared z-score of the bottleneck code. Reconstruction error alone misses anomalies that
# lie close to the normal manifold but far from where normal data sits on it (e.g. offsets along the principal
# direction, which the decoder reproduces); the latent term catches those. The calibration (latent mean/std and the
# two medians) is fitted by each owner on its OWN normal training rows, like its scaler and threshold: it is never
# shared and is not part of the federated weights.

def _codes(w: Weights, x: np.ndarray, chunk: int = 65536) -> tuple[np.ndarray, np.ndarray]:
    model = build(w).eval()
    zs, rs = [], []
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            t = torch.from_numpy(x[i:i + chunk].astype(np.float32))
            z = model.enc(t)
            zs.append(z.numpy()); rs.append(torch.mean((model.dec(z) - t) ** 2, dim=1).numpy())
    if not zs:
        return np.zeros((0, 1)), np.zeros(0)
    return np.concatenate(zs).astype(np.float64), np.concatenate(rs).astype(np.float64)


def calibrate(w: Weights, x_normal: np.ndarray, max_rows: int = 50000, seed: int = 0) -> dict:
    if len(x_normal) > max_rows:
        x_normal = x_normal[np.random.default_rng(seed).choice(len(x_normal), max_rows, replace=False)]
    z, r = _codes(w, x_normal)
    mu, sd = z.mean(0), z.std(0) + 1e-6
    lat = (((z - mu) / sd) ** 2).mean(1)
    return {"mu": mu, "sd": sd, "r_med": float(np.median(r)) + 1e-12, "l_med": float(np.median(lat)) + 1e-12}


def anomaly_scores(w: Weights, x: np.ndarray, cal: dict) -> np.ndarray:
    z, r = _codes(w, x)
    lat = (((z - cal["mu"]) / cal["sd"]) ** 2).mean(1)
    return r / cal["r_med"] + lat / cal["l_med"]
