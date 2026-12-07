"""Federation coordinator. It stores ONLY model weights and update metadata - never company data.

Flow: admin registers a company -> company logs in with its API key -> downloads the cohort's
current global model -> trains locally on its private data -> uploads a clipped weight *delta* ->
when enough companies in the cohort have uploaded, the server FedAvg-aggregates into the next
global model. Cohort = companies sharing a feature schema (domain).

Security scope (honest): API-key auth, update validation, norm clipping, weight caps. There is NO
secure aggregation and NO formal differential-privacy guarantee; a curious server sees each
company's individual update.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from . import model as M
from .domains import COHORT_SCHEMAS

DEFAULT_COHORT_CFG = {"hidden": 32, "latent": 8, "min_clients": 2,
                      "max_update_norm": 20.0, "max_sample_weight": 20000, "init_seed": 1234}


class RegisterReq(BaseModel):
    company: str
    cohort: str


class UpdateReq(BaseModel):
    round: int
    n_samples: int
    delta_b64: str
    train_loss: float | None = None


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def create_app(data_dir: str | Path, admin_token: str | None = None,
               cohort_cfg: dict | None = None) -> FastAPI:
    data = Path(data_dir)
    data.mkdir(parents=True, exist_ok=True)
    admin_token = admin_token or os.environ.get("FED_ADMIN_TOKEN") or secrets.token_urlsafe(16)
    cfg_over = cohort_cfg or {}
    lock = threading.RLock()
    state_file = data / "state.json"
    state: dict = {"clients": {}, "cohorts": {}}
    if state_file.exists():
        state = json.loads(state_file.read_text())
    pending: dict[str, dict[str, dict]] = {}  # cohort -> client_id -> update (in memory only)

    def save():
        state_file.write_text(json.dumps(state, indent=1))

    def weights_path(cohort: str, rnd: int) -> Path:
        return data / f"{cohort}_round{rnd:04d}.npz"

    def ensure_cohort(name: str) -> dict:
        if name not in COHORT_SCHEMAS:
            raise HTTPException(400, f"unknown cohort '{name}', choose from {sorted(COHORT_SCHEMAS)}")
        if name not in state["cohorts"]:
            cfg = {**DEFAULT_COHORT_CFG, **cfg_over.get(name, cfg_over if "min_clients" in cfg_over else {})}
            dim = len(COHORT_SCHEMAS[name])
            w = M.init_weights(dim, cfg["hidden"], cfg["latent"], cfg["init_seed"])
            np.savez_compressed(weights_path(name, 0), **w)
            state["cohorts"][name] = {"round": 0, "cfg": cfg, "history": [], "init": "random (seeded)"}
            save()
        return state["cohorts"][name]

    def load_weights(cohort: str, rnd: int) -> M.Weights:
        with np.load(weights_path(cohort, rnd)) as z:
            return {k: z[k].astype(np.float32) for k in z.files}

    def aggregate(cohort: str) -> dict:
        co = state["cohorts"][cohort]
        ups = pending.get(cohort, {})
        if not ups:
            raise HTTPException(409, "no updates pending")
        base = load_weights(cohort, co["round"])
        cap = co["cfg"]["max_sample_weight"]
        ids = sorted(ups)
        wts = np.array([min(ups[i]["n_samples"], cap) for i in ids], dtype=np.float64)
        wts /= wts.sum()
        new = {k: base[k] + sum(float(wt) * ups[i]["delta"][k] for wt, i in zip(wts, ids)) for k in base}
        co["round"] += 1
        np.savez_compressed(weights_path(cohort, co["round"]), **new)
        rec = {"round": co["round"], "time": time.strftime("%Y-%m-%d %H:%M:%S"),
               "clients": [{"client_id": i, "company": state["clients"][i]["company"],
                            "n_samples": ups[i]["n_samples"], "weight": float(w),
                            "update_norm": ups[i]["norm"], "clipped": ups[i]["clipped"],
                            "train_loss": ups[i]["train_loss"]} for w, i in zip(wts, ids)],
               "global_step_norm": M.norm(M.delta(new, base))}
        co["history"].append(rec)
        pending[cohort] = {}
        save()
        return rec

    def auth(authorization: str = Header(default="")) -> dict:
        key = authorization.removeprefix("Bearer ").strip()
        h = _hash(key)
        for cid, c in state["clients"].items():
            if secrets.compare_digest(c["key_hash"], h):
                return {"client_id": cid, **c}
        raise HTTPException(401, "invalid API key")

    def admin(x_admin_token: str = Header(default="")):
        if not secrets.compare_digest(x_admin_token, admin_token):
            raise HTTPException(403, "admin token required")

    app = FastAPI(title="Federated Anomaly Detection Coordinator")
    app.state.admin_token = admin_token

    @app.post("/admin/register", dependencies=[Depends(admin)])
    def register(req: RegisterReq):
        with lock:
            ensure_cohort(req.cohort)
            cid = f"c{len(state['clients']) + 1:03d}"
            key = secrets.token_urlsafe(24)
            state["clients"][cid] = {"company": req.company, "cohort": req.cohort, "key_hash": _hash(key),
                                     "registered": time.strftime("%Y-%m-%d %H:%M:%S")}
            save()
            return {"client_id": cid, "api_key": key, "cohort": req.cohort}

    @app.post("/admin/aggregate/{cohort}", dependencies=[Depends(admin)])
    def force_aggregate(cohort: str):
        with lock:
            ensure_cohort(cohort)
            return aggregate(cohort)

    @app.get("/v1/model")
    def get_model(c: dict = Depends(auth)):
        with lock:
            co = ensure_cohort(c["cohort"])
            return {"cohort": c["cohort"], "round": co["round"], "features": COHORT_SCHEMAS[c["cohort"]],
                    "weights_b64": M.pack(load_weights(c["cohort"], co["round"])),
                    "submitted_this_round": c["client_id"] in pending.get(c["cohort"], {})}

    @app.post("/v1/update")
    def post_update(req: UpdateReq, c: dict = Depends(auth)):
        with lock:
            cohort = c["cohort"]
            co = ensure_cohort(cohort)
            if req.round != co["round"]:
                raise HTTPException(409, f"stale round: server is at {co['round']}, update is for {req.round}")
            if c["client_id"] in pending.setdefault(cohort, {}):
                raise HTTPException(409, "already submitted for this round")
            if req.n_samples < 1:
                raise HTTPException(400, "n_samples must be >= 1")
            try:
                d = M.unpack(req.delta_b64)
            except Exception:
                raise HTTPException(400, "malformed delta")
            ref = load_weights(cohort, co["round"])
            if set(d) != set(ref) or any(d[k].shape != ref[k].shape for k in ref):
                raise HTTPException(400, "delta shape does not match cohort model")
            if not all(np.isfinite(v).all() for v in d.values()):
                raise HTTPException(400, "non-finite values in delta")
            n = M.norm(d)
            limit = co["cfg"]["max_update_norm"]
            clipped = n > limit
            if clipped:
                d = {k: v * (limit / n) for k, v in d.items()}
            pending[cohort][c["client_id"]] = {"delta": d, "n_samples": req.n_samples, "norm": n,
                                              "clipped": bool(clipped), "train_loss": req.train_loss}
            result = {"accepted": True, "clipped": bool(clipped), "round": co["round"], "aggregated": False}
            if len(pending[cohort]) >= co["cfg"]["min_clients"]:
                rec = aggregate(cohort)
                result.update(aggregated=True, new_round=rec["round"])
            return result

    @app.get("/public/status")
    def public_status():
        with lock:
            return {"cohorts": {n: {"round": c["round"], "min_clients": c["cfg"]["min_clients"],
                                    "waiting_for": c["cfg"]["min_clients"] - len(pending.get(n, {})),
                                    "members": [v["company"] for v in state["clients"].values() if v["cohort"] == n],
                                    "history": c["history"][-30:]} for n, c in state["cohorts"].items()},
                    "note": "server holds model weights only; no company data"}

    @app.get("/", response_class=HTMLResponse)
    def dashboard():
        return DASHBOARD

    return app


DASHBOARD = """<!doctype html><meta charset=utf-8><title>Federation coordinator</title>
<style>body{font:14px system-ui;margin:2rem;max-width:900px}table{border-collapse:collapse;margin:.5rem 0}
td,th{border:1px solid #ccc;padding:3px 8px}h2{margin-top:1.5rem}.k{color:#666}</style>
<h1>Federation coordinator</h1><p class=k>Weights and update metadata only - no company data is stored here.</p><div id=o></div>
<script>async function f(){const s=await (await fetch('/public/status')).json();let h='';
for(const [n,c] of Object.entries(s.cohorts)){h+=`<h2>${n} - round ${c.round}</h2><div class=k>members: ${c.members.join(', ')||'none'}; waiting for ${c.waiting_for} more update(s)</div>
<table><tr><th>round</th><th>time</th><th>company (samples, update norm, clipped)</th><th>global step</th></tr>`;
for(const r of c.history.slice().reverse())h+=`<tr><td>${r.round}</td><td>${r.time}</td><td>${r.clients.map(x=>`${x.company} (${x.n_samples}, ${x.update_norm.toFixed(3)}${x.clipped?', CLIPPED':''})`).join('<br>')}</td><td>${r.global_step_norm.toFixed(4)}</td></tr>`;
h+='</table>'}document.getElementById('o').innerHTML=h||'no cohorts yet'}f();setInterval(f,3000)</script>"""


def main():
    import uvicorn
    # FED_COHORT_CFG e.g. {"cold_chain": {"min_clients": 3}} = aggregate once 3 companies of that cohort uploaded
    cfg = json.loads(os.environ.get("FED_COHORT_CFG", "{}"))
    app = create_app(os.environ.get("FED_DATA_DIR", "fed_server_data"), cohort_cfg=cfg)
    print(f"ADMIN TOKEN: {app.state.admin_token}")
    uvicorn.run(app, host=os.environ.get("FED_HOST", "127.0.0.1"), port=int(os.environ.get("FED_PORT", "8100")))


if __name__ == "__main__":
    main()
