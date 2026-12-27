"""Federation coordinator (the host). Stores model weights and update METADATA only - never company data.

Flow per domain:  host pre-trains a base model (scripts/train_base_models.py) -> it becomes round 0 of the domain
-> a company logs in and downloads the current global model -> trains on its own machine -> uploads a weight
DELTA + row count (+ optional summary metrics it computed locally) -> when `min_clients` companies of the domain
have uploaded, the host FedAvg-aggregates into the next round.

  python -m fedplatform.server            # http://127.0.0.1:8100  (host dashboard)
  env: FED_ADMIN_PASSWORD, FED_HOST, FED_PORT, FED_DATA_DIR

Security scope (honest): password login + bearer tokens, update validation, norm clipping, weight caps, outlier
flags. By default the host sees each company's individual update; with secure aggregation (a domain setting, secure.py)
it sees only their sum.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import model as M
from . import secure as SEC
from .gate import PlatformValidator, Validator, decide, leave_one_out
from .registry import DOMAINS

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).parent / "static"
BASE_MODELS = ROOT / "models" / "base"
DEFAULT_CFG = {"min_clients": 2, "max_update_norm": 25.0, "max_sample_weight": 30000,
               "gate": True, "gate_tolerance": 0.005, "gate_recover": True, "size_limit": 3.0, "secure": False}


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _pw_hash(pw: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), salt.encode(), 100_000).hex()


def json_safe(v):
    """Replace NaN / +-inf (anywhere in a nested structure) by None: strict JSON cannot encode them, and a single one in
    the stored history would otherwise make every dashboard request fail."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [json_safe(x) for x in v]
    return v


class SafeJSONResponse(JSONResponse):
    def render(self, content) -> bytes:
        return super().render(json_safe(content))


def _finite_metrics(m: dict | None) -> dict | None:
    """Keep only finite numeric metric values reported by a company (dashboard data, never used for aggregation)."""
    if not m:
        return m
    return {str(k): float(v) for k, v in m.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)}


COMPANY_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")   # used as a file name for pending updates


def _cos(a: dict, b: dict) -> float:
    va = np.concatenate([v.ravel() for v in a.values()]).astype(np.float64)
    vb = np.concatenate([v.ravel() for v in b.values()]).astype(np.float64)
    d = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(va @ vb / d) if d > 0 else 0.0


ADMIN_ID = "admin"                                  # account id of the platform owner on the shared sign-in page
HANDOFF_SECONDS = 60
LOCAL_URL = re.compile(r"^http://(127\.0\.0\.1|localhost):\d{2,5}$")   # portals run on the company's own machine


def domain_cfg(d: str, cfg: dict) -> dict:
    """Settings of a domain, with defaults for the ones an older saved federation does not know."""
    return {**DEFAULT_CFG, "personal": "personal" in DOMAINS[d], **cfg}


def personal_of(d: str, cfg: dict) -> dict | None:
    """Which layers stay at each company (personalised model), or None when the whole model is shared."""
    return {"layers": "dec.", **DOMAINS[d].get("personal", {})} if domain_cfg(d, cfg)["personal"] else None


class LoginReq(BaseModel):
    company_id: str
    password: str
    portal_url: str | None = None      # where this company's portal runs, so the shared sign-in page can open it


class AccountLoginReq(BaseModel):
    account: str
    password: str


class HandoffReq(BaseModel):
    code: str


class AdminLoginReq(BaseModel):
    password: str


class RegisterReq(BaseModel):
    name: str
    domain: str
    company_id: str | None = None
    password: str | None = None
    synthetic: bool = False        # demo site that trains on generated data (shown as a label on the dashboard)


class CfgReq(BaseModel):
    min_clients: int | None = None
    max_update_norm: float | None = None
    gate: bool | None = None               # validation gate on/off
    gate_recover: bool | None = None       # after a rejection, retry without one company at a time
    size_limit: float | None = None        # shrink updates larger than this many times the round's median; 0 = off
    secure: bool | None = None             # secure aggregation: the host sees only the sum of the updates
    personal: bool | None = None           # keep the decoder at each company, share only the encoder
    gate_tolerance: float | None = None    # allowed drop in platform validation AUC vs the best published model


class UpdateReq(BaseModel):
    round: int
    n_samples: int
    delta_b64: str
    train_loss: float | None = None
    epochs: int | None = None
    lr: float | None = None
    mu: float | None = None
    train_seconds: float | None = None
    dp: dict | None = None
    metrics_before: dict | None = None   # global model on the company's own held-out data (computed locally)
    metrics_after: dict | None = None    # locally trained model on the same data
    data_source: str | None = None       # "real" or "synthetic" (demo sites); a label only, no data


class JoinReq(BaseModel):
    round: int
    public_key: str


class MaskedReq(BaseModel):
    round: int
    attempt: int
    masked_b64: str


SHARED_UI = ROOT / "demo_ui"   # design system shared with the live demo: fonts, logo, ui.js (charts, connectors)


def mount_shared_ui(app: FastAPI) -> None:
    if SHARED_UI.exists():
        app.mount("/demo-ui", StaticFiles(directory=SHARED_UI), name="demo-ui")


def create_app(data_dir: str | Path = "fed_server_data", admin_password: str | None = None,
               cfg_override: dict | None = None, base_dir: Path | None = None,
               validator: Validator | None | str = "platform") -> FastAPI:
    """validator: "platform" (default) checks candidates on data/platform/<domain>/prepared.npz; None disables the
    gate entirely; or any callable (domain, weights) -> {"auc", ...} | None."""
    if validator == "platform":
        validator = PlatformValidator()
    data = Path(data_dir)
    (data / "models").mkdir(parents=True, exist_ok=True)
    base_dir = Path(base_dir) if base_dir else BASE_MODELS
    admin_password = admin_password or os.environ.get("FED_ADMIN_PASSWORD") or secrets.token_urlsafe(9)
    lock = threading.RLock()
    state_file = data / "state.json"
    state: dict = json.loads(state_file.read_text()) if state_file.exists() else \
        {"companies": {}, "domains": {}, "events": []}
    pending: dict[str, dict[str, dict]] = {}       # domain -> company_id -> submitted, not yet aggregated update
    sums: dict[str, dict] = {}                     # secure aggregation: domain -> the sum being collected
    pend_dir = data / "pending"                     # persisted so a host restart does not lose submitted updates

    def persist_pending(d: str, cid: str, u: dict) -> None:
        f = pend_dir / d
        f.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f / f"{cid}.npz", **u["delta"])
        (f / f"{cid}.json").write_text(json.dumps({k: v for k, v in u.items() if k != "delta"}))

    def clear_pending(d: str) -> None:
        for f in (pend_dir / d).glob("*") if (pend_dir / d).exists() else []:
            f.unlink()

    def load_pending() -> None:
        for f in pend_dir.glob("*/*.json") if pend_dir.exists() else []:
            d, cid = f.parent.name, f.stem
            if d in state.get("domains", {}) and cid in state.get("companies", {}) and f.with_suffix(".npz").exists():
                with np.load(f.with_suffix(".npz")) as z:
                    pending.setdefault(d, {})[cid] = {**json.loads(f.read_text()),
                                                      "delta": {k: z[k].astype(np.float32) for k in z.files}}
    load_pending()
    tokens: dict[str, str] = {}                     # token hash -> company_id or "__admin__"
    handoffs: dict[str, tuple[str, float]] = {}     # one-time code hash -> (company_id, expiry)
    demo_portals = json.loads(os.environ.get("FED_DEMO_PORTALS", "{}"))   # {company_id: url}, set by the demo scripts

    def save():
        tmp = state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        tmp.replace(state_file)

    def event(kind: str, msg: str, domain: str | None = None, company: str | None = None):
        state["events"].append({"time": _now(), "kind": kind, "msg": msg, "domain": domain, "company": company})
        state["events"] = state["events"][-500:]

    def wpath(domain: str, rnd: int) -> Path:
        return data / "models" / f"{domain}_round{rnd:04d}.npz"

    def load_w(domain: str, rnd: int) -> M.Weights:
        with np.load(wpath(domain, rnd)) as z:
            return {k: z[k].astype(np.float32) for k in z.files}

    def card(domain: str) -> dict:
        f = base_dir / f"{domain}.json"
        c = json.loads(f.read_text()) if f.exists() else {}
        for k in ("company_evaluation", "federated_simulation"):   # offline research results are not shipped
            c.pop(k, None)
        return c

    def ensure_domain(d: str) -> dict:
        if d not in DOMAINS:
            raise HTTPException(400, f"unknown domain '{d}', choose from {sorted(DOMAINS)}")
        if d not in state["domains"]:
            src = base_dir / f"{d}.npz"
            if src.exists():
                with np.load(src) as z:
                    w = {k: z[k].astype(np.float32) for k in z.files}
                init = "pre-trained base model"
            else:   # fallback so the platform still runs before base models are trained
                from .datasets import module
                dim = len(module(d).FEATURES)
                w = M.init_weights(dim, DOMAINS[d]["model"]["hidden"], DOMAINS[d]["model"]["latent"], 1234)
                init = "random (no base model found - run scripts/train_base_models.py)"
            np.savez_compressed(wpath(d, 0), **w)
            cfg = domain_cfg(d, (cfg_override or {}).get(d, {}))
            state["domains"][d] = {"round": 0, "cfg": cfg, "history": [], "init": init, "created": _now(),
                                   "downloads": 0}
            event("domain", f"domain {d} initialised with {init}", d)
            save()
        return state["domains"][d]

    for d in DOMAINS:
        ensure_domain(d)

    def validate(d: str, w: M.Weights) -> dict | None:
        if validator is None:
            return None
        try:
            return validator(d, w)
        except Exception as e:   # a broken check must never block the federation; it is recorded instead
            return {"error": f"{type(e).__name__}: {e}"}

    def gate_info(d: str) -> dict:
        """Validation AUC of every PUBLISHED model of the domain (round 0 = base) and the best so far."""
        dom = state["domains"][d]
        if "auc" not in (dom.get("validation0") or {}):   # missing, no data yet, or an earlier error: try again
            dom["validation0"] = validate(d, load_w(d, 0))
        by_round = {0: (dom["validation0"] or {}).get("auc")}
        for r in dom["history"]:
            by_round[r["round"]] = r.get("published_validation_auc")
        vals = [v for v in by_round.values() if v is not None]
        return {"by_round": by_round, "best": max(vals) if vals else None}

    def finish(d: str, candidate: M.Weights, agg: M.Weights, accepted: bool, reason: str, v: dict | None, v_ok: dict | None,
               excluded: str | None, gi: dict, clients: list[dict], forced: bool, extra: dict) -> dict:
        """Publish (or keep the previous model), move to the next round and write the round's record."""
        dom = state["domains"][d]
        base, cfg = load_w(d, dom["round"]), domain_cfg(d, dom["cfg"])
        new = candidate if accepted else base
        dom["round"] += 1
        np.savez_compressed(wpath(d, dom["round"]), **new)
        if not accepted:   # kept for audit / download, never served to companies
            np.savez_compressed(data / "models" / f"{d}_round{dom['round']:04d}_rejected.npz", **candidate)
        prev_auc = gi["by_round"].get(dom["round"] - 1)
        gate = {"enabled": bool(cfg["gate"]), "tolerance": float(cfg["gate_tolerance"]), "accepted": accepted,
                "reason": reason, "candidate": v, "excluded": excluded, "best_before": gi["best"], "previous_auc": prev_auc}
        w0 = load_w(d, 0)
        rec = {"round": dom["round"], "time": _now(), "forced": forced, "clients": clients,
               "global_step_norm": M.norm(agg) if accepted else 0.0,
               "candidate_step_norm": M.norm(agg), "distance_from_base": M.norm(M.delta(new, w0)),
               "gate": gate, "published_validation_auc": (v_ok or {}).get("auc") if accepted else prev_auc,
               "layer_step_norms": {k: float(np.linalg.norm(v)) for k, v in agg.items()},
               "flagged": sum(bool(c["flags"]) for c in clients), **extra}
        dom["history"].append(rec)
        pending[d] = {}
        clear_pending(d)
        sums.pop(d, None)
        event("aggregate", f"{d}: round {dom['round']} aggregated from {len(clients)} update(s)"
              + (" (forced by host)" if forced else "")
              + (f", validation AUC {v_ok['auc']:.3f}" if v_ok else ""), d)
        if excluded:
            event("gate", f"{d}: round {dom['round']} published WITHOUT {state['companies'][excluded]['name']} ({reason})", d, excluded)
        if not accepted:
            event("gate", f"{d}: round {dom['round']} candidate REJECTED by the validation gate ({reason})", d)
        save()
        return rec

    def aggregate(d: str, forced: bool = False) -> dict:
        dom = state["domains"][d]
        ups = pending.get(d, {})
        if not ups:
            raise HTTPException(409, "no updates pending for this domain")
        base = load_w(d, dom["round"])
        cap = dom["cfg"]["max_sample_weight"]
        ids = sorted(ups)
        med = float(np.median([ups[i]["norm"] for i in ids]))
        # One huge update must not drown the others. With two companies there is no majority to compare with.
        factor = float(domain_cfg(d, dom["cfg"])["size_limit"])
        top = factor * med if factor and len(ids) > 2 and med > 0 else math.inf
        shrunk = {i for i in ids if min(ups[i]["norm"], dom["cfg"]["max_update_norm"]) > top}
        if shrunk:
            ups = {i: {**u, "delta": {k: v * (top / M.norm(u["delta"])) for k, v in u["delta"].items()}} if i in shrunk else u
                   for i, u in ups.items()}

        def average(who: list[str]) -> tuple[np.ndarray, M.Weights]:
            w = np.array([min(ups[i]["n_samples"], cap) if i in who else 0 for i in ids], dtype=np.float64)
            w /= w.sum()
            return w, {k: sum(float(wt) * ups[i]["delta"][k] for wt, i in zip(w, ids)) for k in base}

        def merged(who: list[str]) -> M.Weights:
            a = average(who)[1]
            return {k: base[k] + a[k] for k in base}
        wts, agg = average(ids)
        candidate = {k: base[k] + agg[k] for k in base}
        cfg = domain_cfg(d, dom["cfg"])
        gi = gate_info(d)
        v = validate(d, candidate)
        v_ok = v if v and "auc" in v else None
        accepted, reason = decide(v_ok, gi["best"], float(cfg["gate_tolerance"]), bool(cfg["gate"]))
        if v and "error" in v:
            reason = f"validation failed ({v['error']}) - published without a check"
        excluded = None
        if not accepted and cfg["gate_recover"]:
            found = leave_one_out(ids, merged, lambda w: validate(d, w), gi["best"], float(cfg["gate_tolerance"]))
            if found:
                np.savez_compressed(data / "models" / f"{d}_round{dom['round'] + 1:04d}_rejected.npz", **candidate)
                excluded, candidate, v_ok = found
                accepted = True
                wts, agg = average([i for i in ids if i != excluded])
                reason = (f"merge of all updates scored {v['auc']:.4f} and was rejected; without {state['companies'][excluded]['name']} "
                          f"it scores {v_ok['auc']:.4f} and is published")
        clients = []
        for wt, i in zip(wts, ids):
            u = ups[i]
            cs = _cos(u["delta"], agg) if len(ids) > 1 else 1.0
            flags = []
            if u["clipped"]:
                flags.append("clipped")
            if len(ids) > 2 and u["norm"] > 3 * med:
                flags.append("norm > 3x median")
            if i in shrunk:
                flags.append("shrunk to the size limit")
            if len(ids) > 1 and cs < 0:
                flags.append("opposes consensus")
            if i == excluded:
                flags.append("left out by the gate")
            clients.append({"company_id": i, "company": state["companies"][i]["name"], "n_samples": u["n_samples"],
                            "weight": float(wt), "update_norm": u["norm"], "clipped": u["clipped"],
                            "cos_to_aggregate": cs, "train_loss": u["meta"].get("train_loss"),
                            "epochs": u["meta"].get("epochs"), "lr": u["meta"].get("lr"), "mu": u["meta"].get("mu"),
                            "train_seconds": u["meta"].get("train_seconds"), "dp": u["meta"].get("dp"),
                            "metrics_before": u["meta"].get("metrics_before"),
                            "metrics_after": u["meta"].get("metrics_after"),
                            "data_source": u["meta"].get("data_source"),
                            "submitted": u["time"], "flags": flags})
        pair = [[_cos(ups[a]["delta"], ups[b]["delta"]) for b in ids] for a in ids]

        def wavg(key, m):
            vals = [(c["weight"], (c.get(key) or {}).get(m)) for c in clients]
            vals = [(w, v) for w, v in vals if v is not None]
            return float(sum(w * v for w, v in vals) / sum(w for w, _ in vals)) if vals else None

        return finish(d, candidate, agg, accepted, reason, v, v_ok, excluded, gi, clients, forced, {
            "pairwise_cos": pair, "pair_ids": ids, "total_samples": int(sum(ups[i]["n_samples"] for i in ids)),
            "mean_train_loss": float(np.mean([c["train_loss"] for c in clients if c["train_loss"] is not None]))
            if any(c["train_loss"] is not None for c in clients) else None,
            "auc_before": wavg("metrics_before", "auc"), "auc_after": wavg("metrics_after", "auc")})

    # ---- secure aggregation: the host only ever holds masked updates and can read nothing but their sum (secure.py) ----
    def need_of(d: str) -> int:
        cfg = domain_cfg(d, state["domains"][d]["cfg"])
        return max(SEC.MIN_GROUP, cfg["min_clients"]) if cfg["secure"] else cfg["min_clients"]

    def is_secure(d: str) -> bool:
        return bool(domain_cfg(d, state["domains"][d]["cfg"])["secure"])

    def waiting(d: str) -> list[str]:
        """Companies that are in for the current round."""
        return sorted(sums[d]["joined"]) if d in sums else sorted(pending.get(d, {}))

    def open_sum(d: str) -> dict:
        if d not in sums:
            dom = state["domains"][d]
            dom["secure_attempt"] = dom.get("secure_attempt", 0) + 1        # never reused, so masks are never reused
            sums[d] = {"attempt": dom["secure_attempt"], "joined": {}, "group": None, "parts": {}}
            save()
        return sums[d]

    def sum_status(d: str, cid: str) -> dict:
        q, cfg = sums[d], domain_cfg(d, state["domains"][d]["cfg"])
        return {"round": state["domains"][d]["round"], "attempt": q["attempt"], "joined": len(q["joined"]), "need": need_of(d),
                "group": q["group"], "sent": len(q["parts"]), "submitted": cid in q["parts"],
                "max_rows": cfg["max_sample_weight"], "max_norm": cfg["max_update_norm"]}

    def shared_shapes(d: str) -> dict[str, tuple]:
        dom = state["domains"][d]
        private = (personal_of(d, dom["cfg"]) or {}).get("layers")
        return {k: v.shape for k, v in M.shared_part(load_w(d, dom["round"]), private).items()}

    def aggregate_sum(d: str) -> dict:
        dom, q = state["domains"][d], sums[d]
        base, cfg = load_w(d, dom["round"]), domain_cfg(d, dom["cfg"])
        ids = [g["company_id"] for g in q["group"]]
        gi, v = gate_info(d), None
        res = {"rows": 0, "auc_before": None, "auc_after": None}
        agg = {k: np.zeros_like(x) for k, x in base.items()}
        try:
            res = SEC.unpack_sum([q["parts"][i] for i in ids], shared_shapes(d))
            size = M.norm(res["delta"])
            if not (res["rows"] <= len(ids) * cfg["max_sample_weight"] and size <= cfg["max_update_norm"] * 1.001):
                raise ValueError(f"the merged update is larger than any honest group could send (norm {size:.3g}, {res['rows']} rows)")
            agg = {**agg, **res["delta"]}
            bad = None
        except ValueError as e:
            res, bad = {"rows": 0, "auc_before": None, "auc_after": None}, str(e)
        candidate = {k: base[k] + agg[k] for k in base}
        if bad:
            accepted, reason, v_ok = False, f"unusable sum: {bad}", None
        else:
            v = validate(d, candidate)
            v_ok = v if v and "auc" in v else None
            accepted, reason = decide(v_ok, gi["best"], float(cfg["gate_tolerance"]), bool(cfg["gate"]))
            if v and "error" in v:
                reason = f"validation failed ({v['error']}) - published without a check"
        hidden = ("weight", "update_norm", "cos_to_aggregate", "train_loss", "epochs", "lr", "mu", "train_seconds", "dp",
                  "metrics_before", "metrics_after", "data_source")
        clients = [{"company_id": i, "company": state["companies"][i]["name"], "n_samples": None, "clipped": False,
                    "submitted": _now(), "flags": [], **{k: None for k in hidden}} for i in ids]
        return finish(d, candidate, agg, accepted, reason, v, v_ok, None, gi, clients, False, {
            "secure": True, "pairwise_cos": [], "pair_ids": [], "total_samples": res["rows"], "mean_train_loss": None,
            "auc_before": res["auc_before"], "auc_after": res["auc_after"]})

    def get_company(cid: str) -> dict:
        if cid not in state["companies"]:
            raise HTTPException(404, "no such company")
        return state["companies"][cid]

    def company_auth(authorization: str = Header(default="")) -> dict:
        t = hashlib.sha256(authorization.removeprefix("Bearer ").strip().encode()).hexdigest()
        cid = tokens.get(t)
        if not cid or cid == "__admin__" or cid not in state["companies"]:
            raise HTTPException(401, "not logged in (invalid or expired token)")
        c = state["companies"][cid]
        if c.get("disabled"):
            raise HTTPException(403, "company account disabled by the host")
        c["last_seen"] = _now()
        return {"company_id": cid, **c}

    def admin_auth(authorization: str = Header(default="")):
        t = hashlib.sha256(authorization.removeprefix("Bearer ").strip().encode()).hexdigest()
        if tokens.get(t) != "__admin__":
            raise HTTPException(401, "host login required")

    app = FastAPI(title="Federated Anomaly Detection - Host", default_response_class=SafeJSONResponse)
    app.state.admin_password = admin_password
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    mount_shared_ui(app)

    def admin_session() -> dict:
        tok = secrets.token_urlsafe(24)
        tokens[hashlib.sha256(tok.encode()).hexdigest()] = "__admin__"
        return {"token": tok}

    # ---------------- company API ----------------
    def digest(t: str) -> str:
        return hashlib.sha256(t.encode()).hexdigest()

    def check_company(cid: str, password: str) -> dict:
        c = state["companies"].get(cid)
        if not c or not secrets.compare_digest(c["pw_hash"], _pw_hash(password, c["salt"])):
            raise HTTPException(401, "wrong account id or password")
        if c.get("disabled"):
            raise HTTPException(403, "company account disabled by the host")
        return c

    def portal_of(cid: str) -> str | None:
        return demo_portals.get(cid) or state["companies"][cid].get("portal_url")

    def open_session(cid: str, portal_url: str | None = None) -> dict:
        c = state["companies"][cid]
        tok = secrets.token_urlsafe(24)
        tokens[digest(tok)] = cid
        c["last_login"] = c["last_seen"] = _now()
        if portal_url and LOCAL_URL.match(portal_url):
            c["portal_url"] = portal_url
        event("login", f"{c['name']} logged in", c["domain"], cid)
        save()
        dom = state["domains"][c["domain"]]
        return {"token": tok, "company_id": cid, "name": c["name"], "domain": c["domain"],
                "domain_title": DOMAINS[c["domain"]]["title"], "round": dom["round"]}

    # One sign-in page for everybody. The account decides what opens: the platform owner gets the host console, a
    # company is sent to its own portal with a one-time code (never its password, never a host token in the URL).
    @app.post("/api/auth/login")
    def account_login(req: AccountLoginReq):
        account = req.account.strip()
        if account.lower() == ADMIN_ID:
            if not secrets.compare_digest(req.password.encode(), admin_password.encode()):
                raise HTTPException(401, "wrong account id or password")
            return {"role": "admin", **admin_session()}
        with lock:
            c = check_company(account, req.password)
            url = portal_of(account)
            out = {"role": "company", "company_id": account, "name": c["name"], "redirect": None}
            if url:
                code, now = secrets.token_urlsafe(24), time.time()
                for k in [k for k, (_, exp) in handoffs.items() if exp < now]:
                    del handoffs[k]
                handoffs[digest(code)] = (account, now + HANDOFF_SECONDS)
                out["redirect"] = f"{url}/#handoff={code}"
            return out

    @app.post("/api/v1/handoff")
    def handoff(req: HandoffReq):
        with lock:
            cid, exp = handoffs.pop(digest(req.code), (None, 0.0))      # single use, whatever happens next
            c = state["companies"].get(cid) if cid else None
            if not c or exp < time.time():
                raise HTTPException(401, "this sign-in link has expired, please sign in again")
            if c.get("disabled"):
                raise HTTPException(403, "company account disabled by the host")
            return open_session(cid)

    @app.post("/api/v1/login")
    def login(req: LoginReq):
        with lock:
            check_company(req.company_id, req.password)
            return open_session(req.company_id, req.portal_url)

    @app.get("/api/v1/me")
    def me(c: dict = Depends(company_auth)):
        with lock:
            d = c["domain"]
            dom = state["domains"][d]
            mine = [{"round": r["round"], "time": r["time"], **{k: v for k, v in x.items() if k != "company"}}
                    for r in dom["history"] for x in r["clients"] if x["company_id"] == c["company_id"]]
            return {"company_id": c["company_id"], "name": c["name"], "domain": d,
                    "domain_info": {k: DOMAINS[d][k] for k in ("title", "summary", "dataset", "dataset_url", "entity",
                                                               "window", "anomaly_definition")},
                    "round": dom["round"], "min_clients": need_of(d), "secure": is_secure(d),
                    "pending": len(waiting(d)), "submitted_this_round": c["company_id"] in waiting(d),
                    "members": sum(1 for x in state["companies"].values() if x["domain"] == d),
                    "my_updates": mine, "global_rounds": [{"round": r["round"], "time": r["time"],
                                                           "participants": len(r["clients"]),
                                                           "auc_before": r["auc_before"], "auc_after": r["auc_after"]}
                                                          for r in dom["history"]]}

    @app.get("/api/v1/model")
    def get_model(c: dict = Depends(company_auth)):
        with lock:
            d = c["domain"]
            dom = state["domains"][d]
            dom["downloads"] = dom.get("downloads", 0) + 1
            event("download", f"{c['name']} downloaded {d} round {dom['round']}", d, c["company_id"])
            save()
            lg = dom["history"][-1].get("gate") if dom["history"] else None
            return {"domain": d, "round": dom["round"], "init": dom["init"], "card": card(d),
                    "public_scale": validator.scale(d) if hasattr(validator, "scale") else None,
                    "federation": dom["created"], "personal": personal_of(d, dom["cfg"]),
                    "last_round_gate": {"accepted": lg["accepted"], "reason": lg["reason"]} if lg else None,
                    "weights_b64": M.pack(load_w(d, dom["round"])), "secure": is_secure(d),
                    "submitted_this_round": c["company_id"] in waiting(d)}

    @app.post("/api/v1/update")
    def post_update(req: UpdateReq, c: dict = Depends(company_auth)):
        with lock:
            d, cid = c["domain"], c["company_id"]
            dom = state["domains"][d]
            if is_secure(d):
                raise HTTPException(409, "this domain uses secure aggregation: plain updates are not accepted")
            if req.round != dom["round"]:
                raise HTTPException(409, f"stale update: the {d} model is at round {dom['round']}, update was "
                                         f"trained on round {req.round}. Download the new model and train again.")
            if cid in pending.setdefault(d, {}):
                raise HTTPException(409, "already submitted for this round; wait for the other companies")
            if req.n_samples < 1:
                raise HTTPException(400, "n_samples must be >= 1")
            for name in ("train_loss", "lr", "mu", "train_seconds"):
                v = getattr(req, name)
                if v is not None and not math.isfinite(v):
                    raise HTTPException(400, f"{name} must be a finite number")
            try:
                delta = M.unpack(req.delta_b64)
            except Exception:
                raise HTTPException(400, "malformed delta")
            ref = load_w(d, dom["round"])
            private = (personal_of(d, dom["cfg"]) or {}).get("layers")
            if private and any(k.startswith(private) for k in delta):
                raise HTTPException(400, "this domain keeps part of the model at each company: the update must not "
                                         "contain those layers. Download the model again and retrain.")
            if private:      # the shared model's own copy of the private layers stays as it is
                delta = {**delta, **{k: np.zeros_like(v) for k, v in ref.items() if k.startswith(private)}}
            if set(delta) != set(ref) or any(delta[k].shape != ref[k].shape for k in ref):
                raise HTTPException(400, "delta does not match the domain model's architecture")
            if not all(np.isfinite(v).all() for v in delta.values()):
                raise HTTPException(400, "non-finite values in delta")
            n = M.norm(delta)
            lim = dom["cfg"]["max_update_norm"]
            clipped = n > lim
            if clipped:
                delta = {k: v * (lim / n) for k, v in delta.items()}
            meta = req.model_dump(exclude={"delta_b64", "round", "n_samples"})
            meta["metrics_before"] = _finite_metrics(meta.get("metrics_before"))
            meta["metrics_after"] = _finite_metrics(meta.get("metrics_after"))
            pending[d][cid] = {"delta": delta, "n_samples": req.n_samples, "norm": n, "clipped": bool(clipped),
                               "meta": meta, "time": _now()}
            persist_pending(d, cid, pending[d][cid])
            event("update", f"{c['name']} submitted an update for {d} round {dom['round']} "
                            f"({req.n_samples} rows, norm {n:.3f}{', clipped' if clipped else ''})", d, cid)
            out = {"accepted": True, "clipped": bool(clipped), "update_norm": n, "round": dom["round"],
                   "aggregated": False, "pending": len(pending[d]), "min_clients": dom["cfg"]["min_clients"]}
            if len(pending[d]) >= dom["cfg"]["min_clients"]:
                rec = aggregate(d)
                out.update(aggregated=True, new_round=rec["round"])
            save()
            return out

    def secure_domain(c: dict, round_: int) -> str:
        d = c["domain"]
        if not is_secure(d):
            raise HTTPException(409, "secure aggregation is not switched on for this domain")
        if round_ != state["domains"][d]["round"]:
            raise HTTPException(409, f"stale update: the {d} model is at round {state['domains'][d]['round']}. Download the new "
                                     "model and train again.")
        return d

    @app.post("/api/v1/secure/join")
    def secure_join(req: JoinReq, c: dict = Depends(company_auth)):
        """A company whose update is ready joins the round's sum. Also used to poll: joining twice changes nothing."""
        with lock:
            d, cid = secure_domain(c, req.round), c["company_id"]
            if not SEC.valid_public_key(req.public_key):
                raise HTTPException(400, "malformed public key")
            q = open_sum(d)
            if cid not in q["joined"]:
                if q["group"]:
                    raise HTTPException(409, "the group for this round is already complete, take part in the next round")
                if req.public_key in q["joined"].values():
                    raise HTTPException(400, "another company already uses this key")
                q["joined"][cid] = req.public_key
                event("update", f"{c['name']} joined the secure sum for {d} round {req.round}", d, cid)
                if len(q["joined"]) >= need_of(d):
                    q["group"] = [{"company_id": i, "name": state["companies"][i]["name"], "public_key": k}
                                  for i, k in sorted(q["joined"].items())]
                save()
            elif q["joined"][cid] != req.public_key:
                raise HTTPException(409, "this company joined with another key; ask the host to restart the round")
            return sum_status(d, cid)

    @app.post("/api/v1/secure/update")
    def secure_update(req: MaskedReq, c: dict = Depends(company_auth)):
        with lock:
            d, cid = secure_domain(c, req.round), c["company_id"]
            q = sums.get(d)
            if not q or q["attempt"] != req.attempt or not q["group"] or cid not in {g["company_id"] for g in q["group"]}:
                raise HTTPException(409, "this sum was restarted, join again")
            if cid in q["parts"]:
                raise HTTPException(409, "already submitted for this round")
            try:
                part = SEC.decode(req.masked_b64)
            except ValueError:
                raise HTTPException(400, "malformed masked update")
            if len(part) != sum(int(np.prod(s)) for s in shared_shapes(d).values()) + SEC.EXTRA:
                raise HTTPException(400, "masked update does not match the domain model's architecture")
            q["parts"][cid] = part
            event("update", f"{c['name']} sent a masked update for {d} round {req.round}", d, cid)
            out = {**sum_status(d, cid), "accepted": True, "aggregated": False}
            if len(q["parts"]) == len(q["group"]):
                out.update(aggregated=True, new_round=aggregate_sum(d)["round"])
            save()
            return out

    # ---------------- host API ----------------
    @app.post("/api/admin/login")
    def admin_login(req: AdminLoginReq):
        if not secrets.compare_digest(req.password.encode(), admin_password.encode()):
            raise HTTPException(401, "wrong host password")
        return admin_session()

    @app.post("/api/admin/companies", dependencies=[Depends(admin_auth)])
    def register(req: RegisterReq):
        name = req.name.strip()
        if (req.company_id or "").lower() == ADMIN_ID:
            raise HTTPException(400, f"'{ADMIN_ID}' is reserved for the platform owner")
        if not name or len(name) > 80:
            raise HTTPException(400, "company name must be 1-80 characters")
        if req.company_id is not None and not COMPANY_ID.match(req.company_id):
            raise HTTPException(400, "company id: letters, digits, '.', '_' or '-' only (max 64), starting with a letter or digit")
        if req.password is not None and len(req.password) < 6:
            raise HTTPException(400, "password must be at least 6 characters")
        with lock:
            ensure_domain(req.domain)
            slug = re.sub(r"-+", "-", "".join(ch if ch.isascii() and ch.isalnum() else "-" for ch in name.lower())).strip("-")[:48]
            base = req.company_id or slug or "company"
            cid, k = base, 2
            while cid in state["companies"] or cid.lower() == ADMIN_ID:
                if req.company_id:
                    raise HTTPException(409, f"company id {cid} already exists")
                cid, k = f"{base}-{k}", k + 1
            pw = req.password or secrets.token_urlsafe(9)
            salt = secrets.token_hex(8)
            state["companies"][cid] = {"name": name, "domain": req.domain, "salt": salt,
                                       "pw_hash": _pw_hash(pw, salt), "registered": _now(),
                                       "last_login": None, "last_seen": None, "disabled": False,
                                       "synthetic": bool(req.synthetic)}
            event("register", f"registered {name} in {req.domain}{' (synthetic demo site)' if req.synthetic else ''}",
                  req.domain, cid)
            save()
            return {"company_id": cid, "password": pw, "domain": req.domain}

    @app.post("/api/admin/companies/{cid}/reset-password", dependencies=[Depends(admin_auth)])
    def reset_pw(cid: str):
        with lock:
            c = get_company(cid)
            pw = secrets.token_urlsafe(9)
            c["salt"] = secrets.token_hex(8)
            c["pw_hash"] = _pw_hash(pw, c["salt"])
            for t, v in list(tokens.items()):
                if v == cid:
                    del tokens[t]
            save()
            return {"company_id": cid, "password": pw}

    @app.post("/api/admin/companies/{cid}/toggle", dependencies=[Depends(admin_auth)])
    def toggle(cid: str):
        with lock:
            c = get_company(cid)
            c["disabled"] = not c.get("disabled")
            event("account", f"{c['name']} {'disabled' if c['disabled'] else 'enabled'}", c["domain"], cid)
            save()
            return {"company_id": cid, "disabled": c["disabled"]}

    @app.post("/api/admin/domains/{d}/aggregate", dependencies=[Depends(admin_auth)])
    def force_aggregate(d: str):
        with lock:
            ensure_domain(d)
            if is_secure(d):
                raise HTTPException(409, "with secure aggregation a round cannot be merged while a company is missing; "
                                         "restart the round without it instead")
            return aggregate(d, forced=True)

    @app.post("/api/admin/domains/{d}/secure/restart", dependencies=[Depends(admin_auth)])
    def secure_restart(d: str):
        """Drop an unfinished sum, e.g. because a company went offline. The others join the new one by themselves."""
        with lock:
            ensure_domain(d)
            if d not in sums:
                raise HTTPException(409, "no secure round is open")
            q = sums.pop(d)
            missing = [g["name"] for g in q["group"] or [] if g["company_id"] not in q["parts"]]
            event("config", f"{d}: secure round restarted" + (f" (still missing: {', '.join(missing)})" if missing else ""), d)
            open_sum(d)
            return {"attempt": sums[d]["attempt"], "missing": missing}

    @app.post("/api/admin/domains/{d}/config", dependencies=[Depends(admin_auth)])
    def set_cfg(d: str, req: CfgReq):
        with lock:
            dom = ensure_domain(d)
            if req.min_clients is not None:
                if req.min_clients < 1:
                    raise HTTPException(400, "min_clients must be >= 1")
                dom["cfg"]["min_clients"] = req.min_clients
            if req.max_update_norm is not None:
                if not (math.isfinite(req.max_update_norm) and req.max_update_norm > 0):
                    raise HTTPException(400, "max_update_norm must be a positive number")
                dom["cfg"]["max_update_norm"] = float(req.max_update_norm)
            if req.gate is not None:
                dom["cfg"]["gate"] = bool(req.gate)
            if req.gate_recover is not None:
                dom["cfg"]["gate_recover"] = bool(req.gate_recover)
            if req.size_limit is not None:
                if not (math.isfinite(req.size_limit) and (req.size_limit == 0 or req.size_limit >= 1)):
                    raise HTTPException(400, "size_limit must be 0 (off) or at least 1")
                dom["cfg"]["size_limit"] = float(req.size_limit)
            if req.personal is not None and bool(req.personal) != domain_cfg(d, dom["cfg"])["personal"]:
                if waiting(d):
                    raise HTTPException(409, "wait until this round is merged before changing which layers are shared")
                dom["cfg"]["personal"] = bool(req.personal)
            if req.secure is not None and bool(req.secure) != is_secure(d):
                if waiting(d):
                    raise HTTPException(409, "wait until this round is merged before changing secure aggregation")
                sums.pop(d, None)
                dom["cfg"]["secure"] = bool(req.secure)
            if req.gate_tolerance is not None:
                if not (math.isfinite(req.gate_tolerance) and 0 <= req.gate_tolerance <= 0.5):
                    raise HTTPException(400, "gate_tolerance must be between 0 and 0.5")
                dom["cfg"]["gate_tolerance"] = float(req.gate_tolerance)
            event("config", f"{d} config changed: {dom['cfg']}", d)
            save()
            return dom["cfg"]

    def company_row(cid: str, c: dict) -> dict:
        dom = state["domains"][c["domain"]]
        ups = [x for r in dom["history"] for x in r["clients"] if x["company_id"] == cid]
        last = ups[-1] if ups else None
        return {"company_id": cid, "name": c["name"], "domain": c["domain"], "registered": c["registered"],
                "last_login": c.get("last_login"), "last_seen": c.get("last_seen"), "disabled": c.get("disabled", False),
                "updates": len(ups), "rows_contributed": int(sum(x["n_samples"] or 0 for x in ups)),
                "pending": cid in waiting(c["domain"]),
                "last_auc_after": (last.get("metrics_after") or {}).get("auc") if last else None,
                "flags": int(sum(bool(x["flags"]) for x in ups)), "portal_url": portal_of(cid),
                "synthetic": c.get("synthetic", False) or any(x.get("data_source") == "synthetic" for x in ups) or
                             (pending.get(c["domain"], {}).get(cid, {}).get("meta", {}).get("data_source") == "synthetic")}

    @app.get("/api/admin/overview", dependencies=[Depends(admin_auth)])
    def overview():
        with lock:
            doms = {}
            for d, dom in state["domains"].items():
                members = [cid for cid, c in state["companies"].items() if c["domain"] == d]
                h = dom["history"]
                gi = gate_info(d)
                lg = h[-1].get("gate") if h else None
                doms[d] = {"title": DOMAINS[d]["title"], "summary": DOMAINS[d]["summary"],
                           "dataset": DOMAINS[d]["dataset"], "round": dom["round"], "init": dom["init"],
                           "cfg": {**domain_cfg(d, dom["cfg"]), "min_clients": need_of(d)},
                           "validation_trend": [gi["by_round"].get(i) for i in range(dom["round"] + 1)],
                           "validation_best": gi["best"],
                           "last_gate": {"accepted": lg["accepted"], "enabled": lg["enabled"],
                                         "auc": (lg.get("candidate") or {}).get("auc")} if lg else None,
                           "rejected": sum(1 for r in h if r.get("gate") and not r["gate"]["accepted"]), "members": len(members), "pending": len(waiting(d)),
                           "pending_ids": waiting(d),
                           "updates": sum(len(r["clients"]) for r in h),
                           "rows": int(sum(r["total_samples"] for r in h)), "downloads": dom.get("downloads", 0),
                           "last_aggregation": h[-1]["time"] if h else None,
                           "auc_before": h[-1]["auc_before"] if h else None,
                           "auc_after": h[-1]["auc_after"] if h else None,
                           "auc_trend": [r["auc_before"] for r in h], "flagged": sum(r["flagged"] for r in h)}
            recent = []                        # latest local-training results reported with updates
            for d, dom in state["domains"].items():
                for cid, u in pending.get(d, {}).items():
                    recent.append({"company_id": cid, "company": state["companies"][cid]["name"], "domain": d,
                                   "round": dom["round"], "time": u["time"], "status": "waiting for round",
                                   "n_samples": u["n_samples"], "data_source": u["meta"].get("data_source"),
                                   "before": (u["meta"].get("metrics_before") or {}).get("auc"),
                                   "after": (u["meta"].get("metrics_after") or {}).get("auc")})
                for r in dom["history"][-6:]:
                    ok = not r.get("gate") or r["gate"]["accepted"]
                    for c in r["clients"]:
                        recent.append({"company_id": c["company_id"], "company": c["company"], "domain": d,
                                       "round": r["round"] - 1, "time": c["submitted"],
                                       "status": "merged" if ok else "merged, gate rejected",
                                       "n_samples": c["n_samples"], "data_source": c.get("data_source"),
                                       "before": (c.get("metrics_before") or {}).get("auc"),
                                       "after": (c.get("metrics_after") or {}).get("auc")})
            recent.sort(key=lambda x: x["time"] or "", reverse=True)
            return {"domains": doms, "companies": [company_row(cid, c) for cid, c in state["companies"].items()],
                    "recent_updates": recent[:12],
                    "events": state["events"][-60:][::-1],
                    "totals": {"companies": len(state["companies"]), "domains": len(state["domains"]),
                               "rounds": sum(d["round"] for d in state["domains"].values()),
                               "updates": sum(len(r["clients"]) for d in state["domains"].values() for r in d["history"]),
                               "rows": int(sum(r["total_samples"] for d in state["domains"].values() for r in d["history"])),
                               "pending": sum(len(waiting(d)) for d in state["domains"]),
                               "synthetic": sum(1 for c in state["companies"].values() if c.get("synthetic"))},
                    "note": "the host stores model weights and update metadata only; no company data"}

    @app.get("/api/admin/domains/{d}", dependencies=[Depends(admin_auth)])
    def domain_detail(d: str):
        with lock:
            dom = ensure_domain(d)
            members = [company_row(cid, c) for cid, c in state["companies"].items() if c["domain"] == d]
            base_card = json.loads((base_dir / f"{d}.json").read_text()) if (base_dir / f"{d}.json").exists() else {}
            gi = gate_info(d)
            return {"domain": d, "info": DOMAINS[d], "round": dom["round"], "init": dom["init"],
                    "cfg": {**domain_cfg(d, dom["cfg"]), "min_clients": need_of(d)}, "validation0": dom.get("validation0"),
                    "validation_best": gi["best"], "validation_available": "auc" in (dom.get("validation0") or {}),
                    "history": dom["history"], "members": members,
                    "pending": [{"company_id": i, "company": state["companies"][i]["name"], "n_samples": u["n_samples"],
                                 "update_norm": u["norm"], "clipped": u["clipped"], "time": u["time"],
                                 "metrics_after": u["meta"].get("metrics_after")}
                                for i, u in sorted(pending.get(d, {}).items())] if not is_secure(d) else
                               [{"company_id": i, "company": state["companies"][i]["name"], "n_samples": None, "update_norm": None,
                                 "clipped": False, "time": None, "metrics_after": None, "sent": i in sums[d]["parts"]}
                                for i in waiting(d)],
                    "base_card": base_card,
                    "events": [e for e in state["events"] if e["domain"] == d][-40:][::-1]}

    @app.get("/api/admin/companies/{cid}", dependencies=[Depends(admin_auth)])
    def company_detail(cid: str):
        with lock:
            c = get_company(cid)
            dom = state["domains"][c["domain"]]
            ups = [{"round": r["round"], "time": r["time"], "participants": len(r["clients"]), **x}
                   for r in dom["history"] for x in r["clients"] if x["company_id"] == cid]
            return {**company_row(cid, c), "domain_title": DOMAINS[c["domain"]]["title"], "updates_detail": ups,
                    "domain_rounds": dom["round"],
                    "events": [e for e in state["events"] if e["company"] == cid][-40:][::-1]}

    @app.get("/api/admin/domains/{d}/model/{rnd}", dependencies=[Depends(admin_auth)])
    def download_round(d: str, rnd: int):
        if d not in state["domains"] or not wpath(d, rnd).exists():
            raise HTTPException(404, "no such model version")
        return FileResponse(wpath(d, rnd), filename=f"{d}_round{rnd}.npz")

    @app.get("/api/public/ping")
    def ping():
        return {"ok": True, "service": "federated host", "domains": list(state["domains"]),
                "titles": {d: DOMAINS[d]["title"] for d in state["domains"]},
                "companies": len(state["companies"])}

    @app.get("/", response_class=HTMLResponse)
    def page():
        return (STATIC / "host.html").read_text(encoding="utf-8")

    @app.get("/favicon.ico")
    def favicon():
        return Response(status_code=204)

    return app


def main():
    import uvicorn
    cfg = json.loads(os.environ.get("FED_DOMAIN_CFG", "{}"))   # e.g. {"cold_chain": {"min_clients": 3}}
    app = create_app(os.environ.get("FED_DATA_DIR", "fed_server_data"), cfg_override=cfg)
    print(f"HOST PASSWORD: {app.state.admin_password}", flush=True)
    uvicorn.run(app, host=os.environ.get("FED_HOST", "127.0.0.1"), port=int(os.environ.get("FED_PORT", "8100")),
                log_level="warning")


if __name__ == "__main__":
    main()
