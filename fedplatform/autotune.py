"""Automatic local-training settings: the company's own machine picks them, nobody types a learning rate.

The company only has NORMAL data to train on, so ordinary validation loss is a poor guide: it keeps improving while
detection gets worse (the model learns to reconstruct faults too). Instead each candidate setting is judged by a
self-made detection test:

  1. split the company's NORMAL training rows into a tuning part and a held-back part (the last 20%)
  2. corrupt a copy of held-back rows (spikes, drifts, frozen sensors, noise, rows mixed from two moments): PSEUDO-anomalies
  3. train the received global model briefly with each candidate on the tuning part
  4. score = AUC of telling the held-back normals from their corrupted copies

The company's real test rows and labels are never read here, so the before/after figures shown in the portal stay an
honest measurement. The platform's recommended setting is always a candidate and is kept unless another one is better
by at least MARGIN, so noise in the score cannot push a company away from it.
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np
from sklearn.metrics import roc_auc_score

from . import model as M

MARGIN = 0.003           # a candidate must beat the recommended setting by this much pseudo-AUC
MAX_ROWS = 8000          # rows used for tuning (a random subset of larger companies)
KINDS = ("spike", "drift", "frozen", "noise", "mixed")


def pseudo_anomalies(x: np.ndarray, seed: int = 0) -> np.ndarray:
    """Corrupted copies of standardized normal rows, one fault pattern per row, from subtle to clear."""
    r = np.random.default_rng(seed)
    out = x.astype(np.float64).copy()
    n, dim = out.shape
    kinds = r.integers(0, len(KINDS), n)
    for i, k in enumerate(kinds):
        idx = r.choice(dim, max(2, int(dim * r.uniform(.06, .2))), replace=False)
        if k == 0:
            out[i, idx] += r.choice([-1, 1], len(idx)) * r.uniform(1.0, 3.5, len(idx))
        elif k == 1:
            d = r.normal(0, 1, dim)
            out[i] += d / np.linalg.norm(d) * np.sqrt(dim) * r.uniform(.25, .7)
        elif k == 2:
            out[i, idx] = r.choice([-1, 1]) * r.uniform(1.0, 2.5)
        elif k == 3:
            out[i] += r.normal(0, r.uniform(.4, 1.0), dim)
        else:                                  # half of the sensors come from another moment: values fine, relations not
            half = r.choice(dim, dim // 2, replace=False)
            out[i, half] = x[r.integers(0, n), half]
    return out.astype(np.float32)


def candidates(rec: dict) -> list[dict]:
    """The recommended setting first, then gentler, stronger and more anchored variants of it."""
    e, lr, mu = int(rec["epochs"]), float(rec["lr"]), float(rec["mu"])
    # The pull towards the shared model (mu) is never weakened: dropping it looks better to every site on its own, but the
    # merged model gets worse, which a single company cannot see (cold chain: merges were rejected by the host's gate).
    raw = [(e, lr, mu), (1, lr, mu), (e, lr * .3, mu), (e, lr * 3, mu), (min(e + 2, 8), lr, mu), (e, lr, max(1.0, 3 * mu))]
    seen, out = set(), []
    for ep, l, m in raw:
        key = (ep, round(min(max(l, 1e-5), 1e-2), 8), m)
        if key not in seen:
            seen.add(key)
            out.append({"epochs": key[0], "lr": key[1], "mu": key[2]})
    return out


def choose(w: M.Weights, x_scaled: np.ndarray, rec: dict, seed: int = 0,
           progress: Callable[[int, int, dict], None] | None = None) -> dict:
    """Pick local-training settings for global model `w` from this company's own standardized normal training rows."""
    t0 = time.time()
    cut = max(1, int(len(x_scaled) * .8))
    fit, held = x_scaled[:cut], x_scaled[cut:]     # rows are in time order: held-back rows are later ones
    if len(fit) < 50 or len(held) < 20:
        return {**{k: rec[k] for k in ("epochs", "lr", "mu")}, "tried": [], "changed": False, "seconds": 0.0,
                "reason": "too little data to compare settings, so the platform's recommendation is used"}
    r = np.random.default_rng(seed)
    if len(fit) > MAX_ROWS:
        fit = fit[np.sort(r.choice(len(fit), MAX_ROWS, replace=False))]
    if len(held) > MAX_ROWS // 4:
        held = held[np.sort(r.choice(len(held), MAX_ROWS // 4, replace=False))]
    fake = pseudo_anomalies(held, seed + 1)
    y = np.r_[np.zeros(len(held), int), np.ones(len(fake), int)]
    both = np.vstack([held, fake])

    def score(weights: M.Weights) -> float:
        return float(roc_auc_score(y, M.anomaly_scores(weights, both, M.calibrate(weights, fit))))

    cands, tried = candidates(rec), []
    for i, c in enumerate(cands):
        if progress:
            progress(i + 1, len(cands), c)
        try:
            new, _ = M.train_local(w, fit, c["epochs"], lr=c["lr"], batch=256, mu=c["mu"], seed=seed,
                                   noise=rec.get("noise", 0.0), weight_decay=rec.get("weight_decay", 0.0))
            s = score(new)
        except (RuntimeError, ValueError):         # diverged: this setting is not usable here
            s = None
        tried.append({**c, "score": s if s is not None and np.isfinite(s) else None, "recommended": i == 0})
    ok = [c for c in tried if c["score"] is not None]
    base = tried[0]["score"]
    best = max(ok, key=lambda c: c["score"]) if ok else tried[0]
    changed = best is not tried[0] and (base is None or best["score"] >= base + MARGIN)
    pick = best if changed else tried[0]
    reason = (f"scored {best['score']:.3f} on this site's own fault test, better than the platform default"
              + (f" ({base:.3f})" if base is not None else "") if changed
              else "no other setting was clearly better on this site's own fault test, so the platform default is used")
    return {"epochs": pick["epochs"], "lr": pick["lr"], "mu": pick["mu"], "tried": tried, "changed": changed,
            "reason": reason, "received_score": score(w), "seconds": round(time.time() - t0, 2)}
