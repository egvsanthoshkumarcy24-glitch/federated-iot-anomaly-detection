"""Company-side engine. Runs INSIDE the company: raw data, features, scaler and alert threshold never leave it.

  Workspace   = the company's folder (company.json + raw/ + local cache): featurize, evaluate, train locally
  HostClient  = talks to the host: login, download the global model, upload a weight delta

Headless use:  python -m fedplatform.client --server http://127.0.0.1:8100 --company-dir data/companies/st-marys \
                   --company-id st-marys --password ... --rounds 1
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from . import model as M
from . import privacy as P
from . import secure as SEC
from .datasets import Prepared, module


class Workspace:
    def __init__(self, folder: str | Path):
        self.dir = Path(folder)
        f = self.dir / "company.json"
        if not f.exists():
            raise FileNotFoundError(f"{f} not found - is this a company folder? (run scripts/setup_data.py)")
        self.info = json.loads(f.read_text())
        self.data: Prepared | None = None
        self.scaler: M.Scaler | None = None
        (self.dir / "models").mkdir(exist_ok=True)
        self.ledger = P.Ledger(self.dir)              # differential privacy: settings and spent budget

    @property
    def domain(self) -> str:
        return self.info["domain"]

    def prepare(self, force: bool = False) -> dict:
        """Featurize this company's raw files locally (cached in prepared.npz)."""
        cache = self.dir / "prepared.npz"
        t = time.time()
        syn = self.info.get("synthetic")
        if cache.exists() and not force:
            self.data, source = Prepared.load(cache), "local cache"
        elif syn:                                    # demo site: generate a new batch of synthetic sensor data
            from .synthetic import generate
            syn["batch"] = int(syn.get("batch", -1)) + 1
            (self.dir / "company.json").write_text(json.dumps(self.info, indent=1))
            self.data = generate(self.domain, int(syn["seed"]), syn["batch"])
            self.data.meta.update(role="company", domain=self.domain)
            self.data.save(cache)
            source = f"synthetic generator, batch {syn['batch']}"
        else:
            self.data = module(self.domain).featurize(self.dir / "raw", self.info["entities"], "company",
                                                      self.info.get("test_entities"))
            self.data.meta.update(role="company", domain=self.domain)
            self.data.save(cache)
            source = "featurized raw files"
        self.scaler = M.Scaler(self.data.x_train)   # LOCAL scaler, fitted on this company's training normals only
        raw_files = sorted(p.name for p in (self.dir / "raw").iterdir()) if (self.dir / "raw").exists() else []
        return {**self.data.summary(), "source": source, "synthetic": bool(syn), "seconds": round(time.time() - t, 2),
                "raw_files": len(raw_files), "raw_bytes": int(sum((self.dir / "raw" / n).stat().st_size for n in raw_files))}

    def _need(self):
        if self.data is None:
            raise RuntimeError("prepare the local data first")

    def evaluate(self, w: M.Weights, pct: float = 99.0, detail: bool = False) -> dict:
        """Score the model on this company's held-out test rows. Anomaly score = calibrated reconstruction + latent
        distance (model.anomaly_scores), calibrated on the company's own training normals; threshold = pct-th
        percentile of the company's own validation scores, i.e. what the company would deploy."""
        self._need()
        d, sc = self.data, self.scaler
        cal = M.calibrate(w, sc(d.x_train))          # local calibration of the anomaly score (never shared)
        thr = float(np.percentile(M.anomaly_scores(w, sc(d.x_val), cal), pct))
        s = M.anomaly_scores(w, sc(d.x_test), cal)
        y = d.y_test
        out = {"threshold": thr, "fpr": float((s[y == 0] >= thr).mean()), "normal_error": float(s[y == 0].mean()),
               "train_error": float(M.scores(w, sc(d.x_train[:5000])).mean()),
               "val_error": float(M.scores(w, sc(d.x_val)).mean())}
        if (y == 1).any():
            out.update(auc=float(roc_auc_score(y, s)), pr_auc=float(average_precision_score(y, s)),
                       recall=float((s[y == 1] >= thr).mean()))
            out["recall_by_type"] = {str(c): float((s[(d.cat_test == c)] >= thr).mean())
                                     for c in np.unique(d.cat_test[y == 1])}
        if detail and (y == 1).any():
            fpr, tpr, _ = roc_curve(y, s)
            k = np.unique(np.linspace(0, len(fpr) - 1, min(len(fpr), 120)).astype(int))
            out["roc"] = {"fpr": fpr[k].round(4).tolist(), "tpr": tpr[k].round(4).tolist()}
            ls = np.log10(np.maximum(s, 1e-6))
            edges = np.linspace(np.percentile(ls, 0.5), np.percentile(ls, 99.5), 41)
            out["hist"] = {"edges": edges.round(3).tolist(),
                           "normal": np.histogram(np.clip(ls[y == 0], edges[0], edges[-1]), edges)[0].tolist(),
                           "anomaly": np.histogram(np.clip(ls[y == 1], edges[0], edges[-1]), edges)[0].tolist(),
                           "threshold": float(np.log10(max(thr, 1e-6)))}
        return out

    def train(self, w: M.Weights, epochs: int, lr: float, mu: float = 0.0, seed: int = 0,
              progress: Callable[[int, float], None] | None = None, noise: float = 0.0,
              weight_decay: float = 0.0) -> tuple[M.Weights, list[float]]:
        """Local training on this company's NORMAL training rows, one epoch at a time (for progress reporting)."""
        self._need()
        losses: list[float] = []

        def cb(epoch, loss):
            losses.append(loss)
            if progress:
                progress(epoch, loss)
        new, _ = M.train_local(w, self.scaler(self.data.x_train), epochs, lr=lr, batch=256, mu=mu, seed=seed,
                               progress=cb, noise=noise, weight_decay=weight_decay)
        return new, losses

    # ---- personalised model: some layers belong to this company and never leave its folder ----
    @property
    def _own_file(self) -> Path:
        """Layers trained without protection must not flow into protected rounds, so the two are kept apart."""
        return self.dir / "models" / ("personal_private.npz" if self.ledger.enabled else "personal.npz")

    def train_private(self, start: M.Weights, g: dict, progress: Callable[[int], None] | None = None) -> tuple[M.Weights, dict]:
        """One round of local training with differential privacy. Uses the platform's recommended settings: choosing them by
        looking at the company's data would itself reveal something. The budget is charged first."""
        self._need()
        if not g.get("public_scale"):
            raise RuntimeError("the host has no public mean/std for this domain, so protected training is not possible")
        rec, x, led = recommended_local(g.get("card"), g.get("personal")), self.data.x_train, self.ledger
        f = self.dir / "models" / "private_scaler.npz"
        batch = hashlib.sha256(x.tobytes()).hexdigest()
        known = f.exists() and str(np.load(f)["batch"]) == batch
        cost = led.round_cost(len(x), rec["epochs"])
        if not known:                                  # once per data batch
            P_mu, P_sd = (np.array(g["public_scale"][k]) for k in ("mu", "sd"))
            sc = P.private_scaler(x, P_mu, P_sd, np.random.default_rng(led.charge(led.scale_cost())))
            np.savez_compressed(f, batch=batch, mu=sc.mu, sd=sc.sd)
        sc = M.Scaler(np.zeros((2, x.shape[1])))
        with np.load(f) as z:
            sc.mu, sc.sd = z["mu"], z["sd"]
        seed = led.charge(cost)
        new = P.train(start, sc(x), cost["q"], cost["steps"], cost["sigma"], rec["lr"], seed, rec["noise"], progress,
                      max(1, cost["steps"] // rec["epochs"]))
        return new, {"epochs": rec["epochs"], "lr": rec["lr"], "mu": 0.0, "privacy": {
            "epsilon": led.d["epsilon"], "delta": led.d["delta"], "spent": led.spent, "sigma": cost["sigma"]}}

    def with_own_layers(self, g: dict) -> M.Weights:
        """The model this company uses: the downloaded shared layers + its own private layers from earlier rounds.
        `g` is what HostClient.model() returned. Without private layers (or before the first round) it is g's model."""
        w, p = dict(g["weights"]), g.get("personal")
        if not p or not self._own_file.exists():
            return w
        with np.load(self._own_file, allow_pickle=False) as z:
            if str(z["federation"]) != str(g.get("federation")) or str(z["layers"]) != p["layers"]:
                return w                                     # belongs to another federation or an older setting
            own = {k: z[k].astype(np.float32) for k in z.files if k.startswith(p["layers"])}
        if set(own) == {k for k in w if k.startswith(p["layers"])} and all(own[k].shape == w[k].shape for k in own):
            w.update(own)
        return w

    def keep_own_layers(self, w: M.Weights, g: dict) -> None:
        """Remember this company's private layers after its update was sent."""
        p = g.get("personal")
        if p:
            np.savez_compressed(self._own_file, federation=str(g.get("federation")), layers=p["layers"],
                                **{k: v for k, v in w.items() if k.startswith(p["layers"])})


def update_of(new: M.Weights, g: dict) -> M.Weights:
    """What is sent to the host: the change of the shared layers only."""
    private = (g.get("personal") or {}).get("layers")
    return M.delta(M.shared_part(new, private), M.shared_part(g["weights"], private))


def privatize(delta: M.Weights, clip: float | None, noise: float, seed: int) -> M.Weights:
    """Clipping + Gaussian noise on the finished update, WITHOUT any guarantee. Kept for scripts that use it; the portal offers
    protected training with a measured budget instead (privacy.py)."""
    if not clip:
        return delta
    n = M.norm(delta)
    out = {k: v * min(1.0, clip / (n + 1e-12)) for k, v in delta.items()}
    if noise > 0:
        rng = np.random.default_rng(seed)
        out = {k: v + rng.normal(0, noise * clip, v.shape).astype(np.float32) for k, v in out.items()}
    return out


class HostClient:
    def __init__(self, server: str, http=None):
        import httpx
        self.http = http or httpx.Client(base_url=server.rstrip("/"), timeout=300)
        self.token: str | None = None

    def _h(self):
        return {"Authorization": f"Bearer {self.token}"}

    @staticmethod
    def _check(r):
        if r.status_code >= 400:
            try:
                msg = r.json().get("detail", r.text)
            except Exception:
                msg = r.text
            raise HostError(r.status_code, str(msg))
        return r.json()

    def login(self, company_id: str, password: str, portal_url: str | None = None) -> dict:
        j = self._check(self.http.post("/api/v1/login", json={"company_id": company_id, "password": password,
                                                              "portal_url": portal_url}))
        self.token = j["token"]
        return j

    def handoff(self, code: str) -> dict:
        """Finish a sign-in that started on the host's sign-in page (one-time code)."""
        j = self._check(self.http.post("/api/v1/handoff", json={"code": code}))
        self.token = j["token"]
        return j

    def me(self) -> dict:
        return self._check(self.http.get("/api/v1/me", headers=self._h()))

    def model(self) -> dict:
        j = self._check(self.http.get("/api/v1/model", headers=self._h()))
        j["weights"] = M.unpack(j.pop("weights_b64"))
        return j

    def secure_join(self, round_: int, public: str) -> dict:
        return self._check(self.http.post("/api/v1/secure/join", headers=self._h(), json={"round": round_, "public_key": public}))

    def secure_update(self, round_: int, attempt: int, masked: str) -> dict:
        return self._check(self.http.post("/api/v1/secure/update", headers=self._h(), json={
            "round": round_, "attempt": attempt, "masked_b64": masked}))

    def upload(self, round_: int, n_samples: int, delta: M.Weights, **meta) -> dict:
        return self._check(self.http.post("/api/v1/update", headers=self._h(), json={
            "round": round_, "n_samples": n_samples, "delta_b64": M.pack(delta), **meta}))


class HostError(Exception):
    def __init__(self, status: int, msg: str):
        super().__init__(msg)
        self.status = status


def send_securely(ws: Workspace, host: HostClient, g: dict, delta: M.Weights, before: float | None, after: float | None,
                  tell: Callable[[dict], None] = lambda s: None, alive: Callable[[], bool] = lambda: True, poll: float = 1.0) -> bool:
    """Take part in the round's secure sum: join, wait until the group is complete, send the masked update, and stay until the
    round is over in case the host has to restart it without a missing company. True = our update was merged."""
    key = SEC.load_key(ws.dir)
    public, log = SEC.public_key(key), ws.dir / "models" / "secure_sent.json"
    used = json.loads(log.read_text()) if log.exists() else []
    sent, last_ok = {}, False
    while alive():
        try:
            st = host.secure_join(g["round"], public)
        except HostError as e:
            if e.status == 409 and "stale" in str(e):
                return last_ok                                 # the round moved on
            raise
        group = st["group"] or []
        tell({**{k: st[k] for k in ("attempt", "joined", "need", "sent", "submitted")}, "group": [
            {"name": x["name"], "me": x["company_id"] == ws.info["company_id"], "fingerprint": SEC.fingerprint(x["public_key"])}
            for x in group]})
        last_ok = st["submitted"]
        if group and not st["submitted"]:
            ctx = SEC.context(str(g.get("federation")), ws.domain, g["round"], st["attempt"], group)
            cid = hashlib.sha256(ctx).hexdigest()
            if cid not in sent:
                if cid in used:      # two different updates under the same masks would reveal their difference
                    raise RuntimeError("an update was already masked for this sum before a restart of this portal; ask the "
                                       "host to restart the round")
                values = SEC.pack_update(delta, len(ws.data.x_train), st["max_rows"], st["max_norm"], before, after)
                masked = SEC.mask(values, key, ws.info["company_id"], group, ctx)
                used = (used + [cid])[-200:]
                log.write_text(json.dumps(used))
                sent[cid] = SEC.encode(masked)
            try:
                if host.secure_update(g["round"], st["attempt"], sent[cid])["aggregated"]:
                    return True
                last_ok = True
            except HostError as e:
                if e.status != 409:
                    raise                                       # 409: restarted in between, join again
        time.sleep(poll)
    return False


def recommended_local(card: dict | None, personal: dict | None = None) -> dict:
    """Local-training settings the platform recommends for this domain (chosen by its model search). Private layers
    may learn faster than shared ones, so a personalised domain can bring its own learning rate."""
    r = {**((card or {}).get("recommended_local") or {}), **({"lr": personal["lr"]} if (personal or {}).get("lr") else {})}
    return {"epochs": int(r.get("epochs", 3)), "lr": float(r.get("lr", 1e-3)), "noise": float(r.get("noise", 0.0)),
            "weight_decay": float(r.get("weight_decay", 0.0)), "mu": float(r.get("mu", 0.0))}


def participate(ws: Workspace, host: HostClient, epochs: int | None = None, lr: float | None = None,
                mu: float | None = None, seed: int = 0) -> dict:
    """One full federation round for a company (download -> evaluate -> train -> evaluate -> upload)."""
    g = host.model()
    rec = recommended_local(g.get("card"), g.get("personal"))
    start = ws.with_own_layers(g)
    epochs, lr = epochs or rec["epochs"], lr or rec["lr"]
    mu = rec["mu"] if mu is None else mu
    if ws.ledger.enabled:
        new, p = ws.train_private(start, g)
        if g.get("secure"):
            res = {"accepted": send_securely(ws, host, g, update_of(new, g), None, None), "secure": True}
        else:
            res = host.upload(g["round"], int(len(ws.data.x_train)), update_of(new, g), epochs=p["epochs"], lr=p["lr"], dp=p["privacy"])
        ws.keep_own_layers(new, g)
        return {"round": g["round"], "before": ws.evaluate(start), "after": ws.evaluate(new), "losses": [], "server": res}
    before = ws.evaluate(start)
    t = time.time()
    new, losses = ws.train(start, epochs, lr, mu, seed=seed + g["round"], noise=rec["noise"],
                           weight_decay=rec["weight_decay"])
    secs = time.time() - t
    after = ws.evaluate(new)
    keep = ("auc", "pr_auc", "recall", "fpr")
    if g.get("secure"):
        ok = send_securely(ws, host, g, update_of(new, g), before.get("auc"), after.get("auc"))
        ws.keep_own_layers(new, g)
        return {"round": g["round"], "before": before, "after": after, "losses": losses, "server": {"accepted": ok, "secure": True}}
    res = host.upload(g["round"], int(len(ws.data.x_train)), update_of(new, g), train_loss=losses[-1],
                      epochs=epochs, lr=lr, mu=mu, train_seconds=round(secs, 2),
                      metrics_before={k: before[k] for k in keep if k in before},
                      metrics_after={k: after[k] for k in keep if k in after})
    ws.keep_own_layers(new, g)
    return {"round": g["round"], "before": before, "after": after, "losses": losses, "server": res}


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Headless company client")
    ap.add_argument("--server", required=True)
    ap.add_argument("--company-dir", required=True)
    ap.add_argument("--company-id", required=True)
    ap.add_argument("--password", required=True)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()
    ws = Workspace(a.company_dir)
    print(ws.prepare())
    host = HostClient(a.server)
    host.login(a.company_id, a.password)
    for r in range(a.rounds):
        out = participate(ws, host, a.epochs, seed=r)
        print(f"round {out['round']}: AUC before {out['before'].get('auc', float('nan')):.3f} "
              f"after {out['after'].get('auc', float('nan')):.3f} -> {out['server']}")


if __name__ == "__main__":
    main()
