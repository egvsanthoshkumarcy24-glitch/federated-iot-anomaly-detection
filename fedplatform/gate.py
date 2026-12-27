"""Validation gate: the host checks every candidate global model on the PLATFORM's own labelled validation set
before it is published.

Companies train on normal data only, so FedAvg rounds can slowly teach the shared model to reconstruct
anomalies too (detection drifts down while the training loss keeps improving). The gate catches that: the host
scores the candidate exactly as a company would (scaler and score calibration fitted on normal training rows, then
ROC AUC on labelled rows) and publishes it only if it is not worse than the best model published so far by more
than a tolerance. A rejected candidate is kept for audit, and the round advances with the previous weights.

The validation data is the platform's own partition (data/platform/<domain>/prepared.npz: x_train for the scaler and
calibration, x_sel / y_sel as the labelled set). It contains no company data.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from . import model as M

Validator = Callable[[str, M.Weights], "dict | None"]


class PlatformValidator:
    """validator(domain, weights) -> {"auc", "pr_auc", "rows", "anomalies"} or None when the domain has no
    platform validation data."""

    def __init__(self, platform_dir: Callable[[str], Path] | None = None, max_rows: int = 20000, seed: int = 0):
        if platform_dir is None:
            from .datasets import platform_dir
        self.platform_dir, self.max_rows, self.seed = platform_dir, max_rows, seed
        self._cache: dict[str, tuple | None] = {}
        self._scales: dict[str, dict] = {}
        self._lock = threading.Lock()

    def _data(self, domain: str):
        with self._lock:
            if domain not in self._cache:
                self._cache[domain] = self._load(domain)
            return self._cache[domain]

    def _load(self, domain: str):
        f = self.platform_dir(domain) / "prepared.npz"
        if not f.exists():
            return None
        from .datasets import Prepared
        p = Prepared.load(f)
        if p.x_sel is None or p.y_sel is None or not (0 < p.y_sel.sum() < len(p.y_sel)):
            return None
        rng = np.random.default_rng(self.seed)
        x, y = p.x_sel, p.y_sel
        if len(y) > self.max_rows:   # stratified subsample keeps the check fast (a few hundred ms)
            pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            k = max(1, int(round(self.max_rows * len(pos) / len(y))))
            idx = np.sort(np.concatenate([rng.choice(pos, min(k, len(pos)), replace=False),
                                          rng.choice(neg, min(self.max_rows - k, len(neg)), replace=False)]))
            x, y = x[idx], y[idx]
        sc = M.Scaler(p.x_train)
        xtr = sc(p.x_train)
        if len(xtr) > 50000:
            xtr = xtr[rng.choice(len(xtr), 50000, replace=False)]
        return xtr, sc(x), y

    def scale(self, domain: str) -> dict | None:
        """Mean and std of the PLATFORM's own rows. Companies that train with differential privacy use them as a public
        starting point, because their own exact mean and std would reveal something about their data."""
        f = self.platform_dir(domain) / "prepared.npz"
        if domain not in self._scales and f.exists():
            from .datasets import Prepared
            sc = M.Scaler(Prepared.load(f).x_train)
            self._scales[domain] = {"mu": sc.mu.tolist(), "sd": sc.sd.tolist()}
        return self._scales.get(domain)

    def __call__(self, domain: str, w: M.Weights) -> dict | None:
        d = self._data(domain)
        if d is None:
            return None
        xtr, x, y = d
        s = M.anomaly_scores(w, x, M.calibrate(w, xtr))
        return {"auc": float(roc_auc_score(y, s)), "pr_auc": float(average_precision_score(y, s)),
                "rows": int(len(y)), "anomalies": int(y.sum())}


def decide(candidate: dict | None, best: float | None, tolerance: float, enabled: bool) -> tuple[bool, str]:
    """Publish the candidate? Compared with the BEST published model so far, so small per-round losses cannot
    accumulate below the tolerance."""
    if candidate is None:
        return True, "no platform validation data for this domain - published without a check"
    if not enabled:
        return True, "gate disabled - published without a check (validation AUC recorded)"
    if best is None or candidate["auc"] >= best - tolerance:
        return True, f"validation AUC {candidate['auc']:.4f} >= best {best if best is not None else float('nan'):.4f} - {tolerance}"
    return False, f"validation AUC {candidate['auc']:.4f} < best {best:.4f} - {tolerance}: candidate rejected, previous model kept"


def leave_one_out(ids: list[str], merge: Callable[[list[str]], M.Weights], validate: Callable[[M.Weights], "dict | None"],
                  best: float | None, tolerance: float) -> tuple[str, M.Weights, dict] | None:
    """After a rejected merge: is there ONE company without whose update the merge passes? Returns (company, model,
    validation) for the best such merge, or None. Needs three companies, so that at least two are left.

    Leaving a company out is not proof that it attacked anybody: its data may simply differ. It also cannot help
    against two or more bad updates in the same round; the previous model is then kept, as before."""
    if len(ids) < 3 or best is None:
        return None
    found = None
    for i in ids:
        w = merge([x for x in ids if x != i])
        v = validate(w)
        if v and "auc" in v and v["auc"] >= best - tolerance and (found is None or v["auc"] > found[2]["auc"]):
            found = (i, w, v)
    return found
