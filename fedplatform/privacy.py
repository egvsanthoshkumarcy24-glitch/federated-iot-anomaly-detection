"""Differential privacy with a measured budget, applied inside the company before anything is sent.

Guarantee (record level): whether one training row was in the company's data changes the probability of anything the host can
see by at most a factor e^epsilon, except with probability delta. A smaller epsilon is stronger.

  training    DP-SGD (Abadi et al. 2016): every step takes a random sample of rows, limits each row's gradient to CLIP and adds
              Gaussian noise. Implemented here with torch.func, no extra package.
  scaling     the model needs standardised input, and an ordinary mean/std would leak. They are estimated once with the Gaussian
              mechanism, relative to the platform's public mean/std.
  accounting  Renyi differential privacy of the subsampled Gaussian mechanism (Mironov, Talwar, Zhang 2019) with the conversion
              to (epsilon, delta) of Balle et al. 2020. All rounds add up in privacy.json in the company's folder. The file is
              charged BEFORE training and is never reset; training is refused once the budget is used up.

Not covered: the row count, updates sent while protection was off (counted and shown), several rows of the same person or
machine (the guarantee is per row), and the use of ordinary instead of cryptographic random numbers for the noise.
"""
from __future__ import annotations

import json
import math
import secrets
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from . import model as M

ORDERS = [*range(2, 65), 72, 80, 96, 128, 192, 256, 512]
CLIP = 0.1                   # largest gradient norm of one row (fixed, not chosen from company data)
DELTA = 1e-5
BATCH = 256                  # expected rows per step
SCALE_SIGMA = 10.0           # noise multiplier of the one-time mean/std estimate
SCALE_LIMIT = 5.0            # values further than this from the public mean (in public std) are cut off for the estimate


# ---- accounting ----
@lru_cache(maxsize=512)
def rdp_step(q: float, sigma: float) -> np.ndarray:
    """Renyi divergence of one subsampled Gaussian step, for every order in ORDERS (integer orders, exact formula)."""
    if q >= 1:
        return np.array([a / (2 * sigma ** 2) for a in ORDERS])
    out = []
    for a in ORDERS:
        t = [math.lgamma(a + 1) - math.lgamma(k + 1) - math.lgamma(a - k + 1) + (a - k) * math.log1p(-q)
             + (k * math.log(q) if k else 0.0) + (k * k - k) / (2 * sigma ** 2) for k in range(a + 1)]
        m = max(t)
        out.append(max(0.0, (m + math.log(sum(math.exp(x - m) for x in t))) / (a - 1)))
    return np.array(out)


def epsilon_of(rdp: np.ndarray, delta: float) -> float:
    if not rdp.any():
        return 0.0
    return float(max(0.0, min(r + math.log((a - 1) / a) - (math.log(delta) + math.log(a)) / (a - 1) for a, r in zip(ORDERS, rdp))))


def total(entries: list[dict]) -> np.ndarray:
    return sum((e["steps"] * rdp_step(e["q"], e["sigma"]) for e in entries), np.zeros(len(ORDERS)))


def steps_for(n: int, epochs: int) -> tuple[float, int]:
    """(sampling rate, steps) of one round."""
    q = min(1.0, BATCH / n)
    return q, max(1, round(epochs / q))


def calibrate(entries: list[dict], q: float, steps: int, epsilon: float, delta: float) -> float:
    """Smallest noise multiplier with which `steps` more steps keep the total within epsilon."""
    before = total(entries)
    if epsilon_of(before, delta) >= epsilon:
        raise ValueError("the privacy budget is already used up")

    def fits(s: float) -> bool:
        return epsilon_of(before + steps * rdp_step(q, s), delta) <= epsilon
    lo, hi = .3, 1.0
    while not fits(hi):
        lo, hi = hi, hi * 2
        if hi > 2000:
            raise ValueError("this budget is too small for the data and the number of rounds")
    if fits(lo):
        return lo
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if fits(mid) else (mid, hi)
    return hi


# ---- mechanisms ----
def private_scaler(x: np.ndarray, public_mu: np.ndarray, public_sd: np.ndarray, rng: np.random.Generator) -> M.Scaler:
    """Mean and std of the rows with noise. One use of the Gaussian mechanism with multiplier SCALE_SIGMA."""
    z = np.clip((x.astype(np.float64) - public_mu) / public_sd, -SCALE_LIMIT, SCALE_LIMIT)
    v = np.hstack([z, z ** 2 / SCALE_LIMIT])                      # both parts are within +-SCALE_LIMIT
    limit = 2 * math.sqrt(x.shape[1])                             # rows with a larger norm are shrunk to it
    v *= np.minimum(1, limit / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12))
    m = (v.sum(0) + rng.normal(0, SCALE_SIGMA * limit, v.shape[1])) / len(x)
    d = x.shape[1]
    sc = M.Scaler(np.zeros((2, d)))
    sc.mu = public_mu + m[:d] * public_sd
    sc.sd = public_sd * np.sqrt(np.clip(m[d:] * SCALE_LIMIT - m[:d] ** 2, .05 ** 2, None))
    return sc


def train(start: M.Weights, x: np.ndarray, q: float, steps: int, sigma: float, lr: float, seed: int, noise: float = 0.0,
          progress=None, report_every: int = 0) -> M.Weights:
    """DP-SGD with Adam. `seed` must be fresh randomness in real use (see Ledger.charge)."""
    model = M.build(start)
    params = {k: p.detach().clone() for k, p in model.named_parameters()}
    g = torch.Generator().manual_seed(seed)
    data = torch.from_numpy(x.astype(np.float32))
    leaves = [torch.nn.Parameter(p) for p in params.values()]
    opt = torch.optim.Adam(leaves, lr=lr)

    def loss(p, inp, target):
        return ((torch.func.functional_call(model, p, (inp[None],))[0] - target) ** 2).mean()
    grads = torch.func.vmap(torch.func.grad(loss), in_dims=(None, 0, 0))
    for s in range(steps):
        pick = torch.rand(len(data), generator=g) < q
        b = data[pick]
        total_g = [torch.zeros_like(p) for p in leaves]
        for i in range(0, len(b), 512):
            t = b[i:i + 512]
            inp = t + noise * torch.randn(t.shape, generator=g) if noise > 0 else t
            gs = grads(dict(zip(params, (p.detach() for p in leaves))), inp, t)
            size = torch.sqrt(sum((v.reshape(len(t), -1) ** 2).sum(1) for v in gs.values()))
            f = (CLIP / size.clamp_min(1e-12)).clamp_max(1.0)
            total_g = [a + torch.einsum("n,n...->...", f, v) for a, v in zip(total_g, gs.values())]
        for p, v in zip(leaves, total_g):
            p.grad = (v + sigma * CLIP * torch.randn(v.shape, generator=g)) / (q * len(data))
        opt.step()
        if progress and report_every and (s + 1) % report_every == 0:
            progress((s + 1) // report_every)
    return {k: p.detach().numpy().astype(np.float32).copy() for k, p in zip(params, leaves)}


class BudgetError(RuntimeError):
    """The privacy budget does not allow another round."""


class Ledger:
    """The company's privacy settings and everything already spent. One file, never reset by the program."""

    def __init__(self, folder: str | Path):
        self.file = Path(folder) / "privacy.json"
        self.d = json.loads(self.file.read_text()) if self.file.exists() else \
            {"enabled": False, "epsilon": None, "delta": DELTA, "rounds": None, "sigma": None, "spent": [], "unprotected": 0}

    def save(self) -> None:
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.d, indent=1))
        tmp.replace(self.file)

    @property
    def enabled(self) -> bool:
        return bool(self.d["enabled"])

    @property
    def spent(self) -> float:
        return epsilon_of(total(self.d["spent"]), self.d["delta"])

    def plan(self, epsilon: float, rounds: int, n: int, epochs: int) -> None:
        """Choose the noise so that `rounds` more rounds fit into `epsilon`, counting what was already spent."""
        q, steps = steps_for(n, epochs)
        sigma = calibrate(self.d["spent"] + [self.scale_cost()], q, steps * rounds, epsilon, self.d["delta"])
        self.d.update(enabled=True, epsilon=epsilon, rounds=rounds, sigma=sigma)
        self.save()

    def off(self) -> None:
        self.d["enabled"] = False
        self.save()

    @staticmethod
    def scale_cost() -> dict:
        return {"what": "mean and std", "q": 1.0, "sigma": SCALE_SIGMA, "steps": 1}

    def round_cost(self, n: int, epochs: int) -> dict:
        q, steps = steps_for(n, epochs)
        return {"what": "training", "q": q, "sigma": self.d["sigma"], "steps": steps}

    def rounds_left(self, n: int, epochs: int) -> int:
        if not self.enabled:
            return 0
        c, r, k = self.round_cost(n, epochs), total(self.d["spent"]), 0
        one = c["steps"] * rdp_step(c["q"], c["sigma"])
        while k < 1000 and epsilon_of(r + (k + 1) * one, self.d["delta"]) <= self.d["epsilon"] + 1e-6:
            k += 1
        return k

    def charge(self, cost: dict) -> int:
        """Book the cost BEFORE the data is used, or refuse. Returns a fresh random seed for the noise."""
        after = epsilon_of(total(self.d["spent"] + [cost]), self.d["delta"])
        if after > self.d["epsilon"] + 1e-6:
            raise BudgetError(f"privacy budget used up: this would bring the total to epsilon {after:.2f}, the limit is "
                              f"{self.d['epsilon']:g}. Nothing was trained or sent.")
        self.d["spent"].append({**cost, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        self.save()
        return secrets.randbits(62)
