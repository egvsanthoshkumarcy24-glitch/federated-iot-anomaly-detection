"""Company-side client. Runs INSIDE the company. Raw data, scaler and threshold never leave it.

Per round: download global weights -> evaluate them locally -> train on local benign data ->
(optional) clip + noise the delta -> upload only the delta and a sample count.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from . import model as M


class LocalData:
    """Splits one company's windows: benign 70/15/15 (train/val/test); attacks (if any) go to test."""

    def __init__(self, x: np.ndarray, y: np.ndarray, seed: int = 0):
        rng = np.random.default_rng(seed)
        b = rng.permutation(np.where(y == 0)[0])
        n_tr, n_va = int(0.7 * len(b)), int(0.15 * len(b))
        self.train_idx, self.val_idx, test_b = b[:n_tr], b[n_tr:n_tr + n_va], b[n_tr + n_va:]
        self.test_idx = np.concatenate([test_b, np.where(y == 1)[0]])
        self.x, self.y = x.astype(np.float64), y
        mu = self.x[self.train_idx].mean(0)
        sd = self.x[self.train_idx].std(0)
        self.mu, self.sd = mu, np.where(sd > 1e-8, sd, 1.0)  # LOCAL scaler: never uploaded

    def scaled(self, idx):
        return ((self.x[idx] - self.mu) / self.sd).astype(np.float32)


def evaluate(w: M.Weights, d: LocalData, pct: float = 99.0) -> dict:
    """Local evaluation. Threshold = pct-th percentile of this company's own benign validation error."""
    thr = float(np.percentile(M.scores(w, d.scaled(d.val_idx)), pct))
    s = M.scores(w, d.scaled(d.test_idx))
    y = d.y[d.test_idx]
    out = {"threshold": thr, "fpr": float((s[y == 0] >= thr).mean())}
    if (y == 1).any():
        out.update(auc=float(roc_auc_score(y, s)), pr_auc=float(average_precision_score(y, s)),
                   recall=float((s[y == 1] >= thr).mean()))
    return out


class FedClient:
    def __init__(self, base_url: str, api_key: str, data: LocalData, http=None):
        if http is None:
            import httpx
            http = httpx.Client(base_url=base_url, timeout=120)
        self.http, self.data = http, data
        self.h = {"Authorization": f"Bearer {api_key}"}
        self.log: list[dict] = []

    def fetch(self) -> dict:
        r = self.http.get("/v1/model", headers=self.h)
        r.raise_for_status()
        j = r.json()
        j["weights"] = M.unpack(j["weights_b64"])
        return j

    def participate(self, epochs: int = 3, lr: float = 1e-3, mu: float = 0.0, seed: int = 0,
                    dp_clip: float | None = None, dp_noise: float = 0.0) -> dict:
        info = self.fetch()
        g = info["weights"]
        before = evaluate(g, self.data)  # how good is the model we were just given?
        new, loss = M.train_local(g, self.data.scaled(self.data.train_idx), epochs, lr, mu=mu,
                                  seed=seed + info["round"])
        d = M.delta(new, g)
        if dp_clip:  # client-side clipping + Gaussian noise (no formal epsilon accounting here)
            n = M.norm(d)
            d = {k: v * min(1.0, dp_clip / (n + 1e-12)) for k, v in d.items()}
            if dp_noise > 0:
                rng = np.random.default_rng(seed + 17)
                d = {k: v + rng.normal(0, dp_noise * dp_clip, v.shape).astype(np.float32) for k, v in d.items()}
        r = self.http.post("/v1/update", headers=self.h, json={
            "round": info["round"], "n_samples": int(len(self.data.train_idx)),
            "delta_b64": M.pack(d), "train_loss": loss})
        r.raise_for_status()
        rec = {"round": info["round"], "global_model_eval": before, "update_norm": M.norm(d),
               "train_loss": loss, "server": r.json()}
        self.log.append(rec)
        return rec

    def local_only_baseline(self, init: M.Weights, epochs: int, seed: int = 0) -> dict:
        w, _ = M.train_local(init, self.data.scaled(self.data.train_idx), epochs, seed=seed)
        return evaluate(w, self.data)


def main():
    import argparse

    import pandas as pd
    ap = argparse.ArgumentParser(description="Run a company's federated client on its own CSV (columns: features..., label)")
    ap.add_argument("--server", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=3)
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    y = df["label"].to_numpy() if "label" in df else np.zeros(len(df), dtype=int)
    x = df.drop(columns=[c for c in ("label", "attack_category") if c in df]).to_numpy(float)
    c = FedClient(a.server, a.key, LocalData(x, y))
    for _ in range(a.rounds):
        print(c.participate(epochs=a.epochs))


if __name__ == "__main__":
    main()
