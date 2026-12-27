"""Company portal - runs on the COMPANY's own machine and binds to 127.0.0.1 only.

  python -m fedplatform.company_app --company-dir data/companies/st-marys --port 8201

Steps in the page: log in to the host -> download the domain's model (base model in round 0) -> prepare local data
-> train locally (live progress) -> compare before/after on local held-out data -> upload ONLY the weight delta.
Autopilot (/api/autopilot) does all of that by itself, with settings chosen on this machine (autotune.py).
"""
from __future__ import annotations

import argparse
import os
import secrets
import threading
import time
import traceback
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import autotune
from . import model as M
from . import privacy as P
from .client import HostClient, HostError, Workspace, privatize, recommended_local, send_securely, update_of
from .server import SafeJSONResponse, mount_shared_ui

STATIC = Path(__file__).parent / "static"
KEEP = ("auc", "pr_auc", "recall", "fpr")
AUTO_POLL = 2.0      # seconds between autopilot checks for a new round
AUTO_GAP = 10.0      # least seconds between two autopilot rounds, so people can follow and the machine stays usable


class LoginReq(BaseModel):
    server: str = Field(..., min_length=1)
    company_id: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class HandoffReq(BaseModel):
    code: str = Field(..., min_length=1)


class AutopilotReq(BaseModel):
    enabled: bool
    rounds: int | None = Field(None, ge=1, le=1000)   # None = every round until switched off


class PrivacyReq(BaseModel):
    enabled: bool
    epsilon: float = Field(4.0, ge=0.1, le=50)
    rounds: int = Field(20, ge=1, le=500)


class TrainReq(BaseModel):
    auto: bool = False                                # choose epochs, lr and mu on this machine (autotune.py)
    epochs: int = Field(3, ge=1, le=50)
    lr: float | None = Field(None, gt=0, le=1)        # None -> the domain's recommended learning rate (model card)
    mu: float | None = Field(None, ge=0, le=10)       # None -> the domain's recommended FedProx mu
    dp_clip: float | None = Field(None, gt=0, le=1000)
    dp_noise: float = Field(0.0, ge=0, le=10)


OPEN_API = ("/api/login", "/api/handoff", "/api/session")      # usable before signing in


def create_company_app(company_dir: str | Path, http=None, server: str | None = None,
                       portal_url: str | None = None) -> FastAPI:
    """server: the host this portal belongs to. portal_url: this portal's own address (told to the host at sign-in).
    `http` lets tests inject an httpx-compatible client bound to an in-process host."""
    server = server or os.environ.get("FED_HOST_URL") or "http://127.0.0.1:8100"
    ws = Workspace(company_dir)
    S: dict = {"host": None, "server": None, "login": None, "me": None, "global": None, "before": None,
               "shared": None, "trained": None, "data_summary": None, "log": [], "job": None, "tuned": None, "secure": None,
               "auto": {"enabled": False, "rounds": None, "done": 0, "stage": "off", "message": "", "error": None}}
    lock = threading.Lock()
    app = FastAPI(title=f"Company portal - {ws.info['name']}", default_response_class=SafeJSONResponse)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    mount_shared_ui(app)
    # Browser sessions of this portal. Browsers share cookies between ports, so the name carries the company id.
    sessions: set[str] = set()
    cookie = f"portal_{ws.info['company_id']}"

    @app.middleware("http")
    async def signed_in_only(request: Request, call_next):
        p = request.url.path
        if p.startswith("/api/") and p not in OPEN_API and request.cookies.get(cookie) not in sessions:
            return SafeJSONResponse({"detail": "please sign in"}, status_code=401)
        return await call_next(request)

    def host_call(fn):
        try:
            return fn()
        except HostError as e:
            raise HTTPException(e.status, f"host: {e}")
        except HTTPException:
            raise
        except Exception as e:   # transport errors
            raise HTTPException(502, f"cannot reach the host: {e}")

    def need(key, msg):
        if not S[key]:
            raise HTTPException(409, msg)

    def run_job(kind: str, fn, wait: bool = False):
        with lock:
            if S["job"] and S["job"]["status"] == "running":
                raise HTTPException(409, f"busy: {S['job']['kind']} is running")
            S["job"] = {"kind": kind, "status": "running", "started": time.time(), "progress": [], "error": None}
        job = S["job"]

        def target():
            try:
                job["result"] = fn(job)
                job["status"] = "done"
            except Exception as e:
                job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"
                traceback.print_exc()
            job["seconds"] = round(time.time() - job["started"], 2)
        if wait:
            target()
        else:
            threading.Thread(target=target, daemon=True).start()
        return {"started": kind}

    def enter(host: HostClient, j: dict, address: str, response: Response) -> dict:
        """Common end of both sign-in ways: only this company's own account may open this portal."""
        if j["company_id"] != ws.info["company_id"]:
            raise HTTPException(403, f"this is the portal of {ws.info['name']}; the account {j['company_id']} belongs to "
                                     "another company")
        if j["domain"] != ws.domain:
            raise HTTPException(400, f"this company folder holds {ws.domain} data but the account is in {j['domain']}")
        same = S["host"] is not None and S["server"] == address
        if not same:                # first sign-in or another host: nothing from before applies
            if S["server"] and S["server"] != address:
                S["log"] = []
            S["auto"].update(enabled=False, stage="off", message="", error=None)
            S["global"] = S["trained"] = S["before"] = S["shared"] = S["tuned"] = S["secure"] = None
        S.update(host=host, server=address, login=j)
        S["me"] = host_call(host.me)
        tok = secrets.token_urlsafe(24)
        sessions.add(tok)
        response.set_cookie(cookie, tok, httponly=True, samesite="strict", path="/")
        return S["me"]

    @app.post("/api/login")
    def login(req: LoginReq, response: Response):
        host = HostClient(req.server, http=http)
        j = host_call(lambda: host.login(req.company_id.strip(), req.password, portal_url))
        return enter(host, j, req.server, response)

    @app.post("/api/handoff")
    def handoff(req: HandoffReq, response: Response):
        """Sign-in that started on the host's page. The code is only ever sent to this portal's configured host."""
        host = HostClient(server, http=http)
        return enter(host, host_call(lambda: host.handoff(req.code)), server, response)

    @app.post("/api/logout")
    def logout(request: Request, response: Response):
        sessions.discard(request.cookies.get(cookie))
        response.delete_cookie(cookie, path="/")
        if not sessions:                                   # nobody left: stop working on the company's behalf
            S["auto"].update(enabled=False, stage="off", message="", error=None)
            S["host"] = S["me"] = None
        return {"signed_in": False}

    @app.get("/api/session")
    def session(request: Request):
        return {"signed_in": request.cookies.get(cookie) in sessions, "server": server,
                "company": {k: ws.info.get(k) for k in ("company_id", "name", "domain")}}

    @app.post("/api/refresh")
    def refresh():
        need("host", "log in first")
        S["me"] = host_call(S["host"].me)
        return S["me"]

    # ---- the four pieces of a round; used by the buttons and by the autopilot ----
    def look() -> None:
        """Evaluate the model this company holds. With private layers, also the shared model alone for comparison."""
        g = S["global"]
        S["start"] = ws.with_own_layers(g)
        own = any(S["start"][k] is not g["weights"][k] for k in g["weights"])
        S["before"] = ws.evaluate(S["start"], detail=True) if ws.data is not None else None
        S["shared"] = ws.evaluate(g["weights"]) if own and ws.data is not None else None

    def do_download(j) -> dict:
        g = host_call(S["host"].model)
        np.savez_compressed(ws.dir / "models" / f"global_round{g['round']:04d}.npz", **g["weights"])
        S["global"], S["trained"], S["secure"] = g, None, None
        look()
        S["me"] = host_call(S["host"].me)
        return {"round": g["round"], "init": g["init"]}

    def do_prepare(j, force: bool = False) -> dict:
        S["data_summary"] = ws.prepare(force=force)
        if force:
            S["tuned"] = None       # new data: the settings chosen for the previous batch no longer apply
        if force and S["trained"] and not S["trained"]["uploaded"]:
            S["trained"] = None     # new data batch: the local model was trained on the previous one, retrain first
        if S["global"]:
            look()
        return S["data_summary"]

    def do_tune(j) -> dict:
        """Settings for this site, chosen once per data batch and domain model line, then reused every round."""
        g, d = S["global"], g_domain()
        if S["tuned"] and S["tuned"]["domain"] == d and S["tuned"]["personal"] == g.get("personal") and \
                (S["tuned"].get("cautious") or (g.get("last_round_gate") or {}).get("accepted") is not False):
            return S["tuned"]
        rec = recommended_local(g.get("card"), g.get("personal"))
        rec.update({k: v for k, v in (ws.info.get("train_defaults") or {}).items() if k in ("epochs", "lr", "mu")})
        if (g.get("last_round_gate") or {}).get("accepted") is False:
            # The merged model of the last round was not good enough. What suits this site alone may not suit the group, so
            # stay with the platform's setting from now on (until there is new data).
            S["tuned"] = {**{k: rec[k] for k in ("epochs", "lr", "mu")}, "tried": [], "changed": False, "seconds": 0.0, "domain": d,
                          "round": g["round"], "personal": g.get("personal"), "cautious": True,
                          "reason": "the last merged round was rejected, so the platform's recommended setting is used"}
            return S["tuned"]
        j["stage"] = "tuning"
        t = autotune.choose(S["start"], ws.scaler(ws.data.x_train), rec, seed=0,
                            progress=lambda i, n, c: j.update(tuning={"at": i, "of": n, "setting": c}))
        S["tuned"] = {**t, "domain": d, "round": g["round"], "personal": g.get("personal")}
        return S["tuned"]

    def g_domain() -> str:
        return S["global"].get("domain") or ws.domain

    def do_train_private(j, g: dict, rec: dict) -> dict:
        j.update(stage="training", epochs=rec["epochs"])
        t = time.time()
        new, params = ws.train_private(S["start"], g, lambda e: j["progress"].append({"epoch": e, "loss": None}))
        delta = update_of(new, g)
        S["trained"] = {"round": g["round"], "weights": new, "delta": delta, "losses": [None], "after": ws.evaluate(new, detail=True),
                        "params": {**params, "dp_clip": None, "dp_noise": 0.0}, "seconds": round(time.time() - t, 2),
                        "uploaded": False, "delta_norm": M.norm(delta), "tuning": None, "private": True}
        return {"delta_norm": M.norm(delta)}

    def privacy_state() -> dict:
        led, n = ws.ledger, len(ws.data.x_train) if ws.data is not None else None
        ep = recommended_local(S["global"].get("card"), S["global"].get("personal"))["epochs"] if S["global"] else None
        return {"enabled": led.enabled, "epsilon": led.d["epsilon"], "delta": led.d["delta"], "rounds": led.d["rounds"],
                "spent": led.spent, "rounds_done": sum(e["what"] == "training" for e in led.d["spent"]),
                "unprotected": led.d["unprotected"], "ready": bool(n and ep),
                "available": bool(S["global"] and S["global"].get("public_scale")),
                "rounds_left": led.rounds_left(n, ep) if led.enabled and n and ep else None}

    def do_train(j, req: TrainReq) -> dict:
        g = S["global"]
        rec = recommended_local(g.get("card"), g.get("personal"))
        chosen = None
        if ws.ledger.enabled:
            return do_train_private(j, g, rec)
        if req.auto:
            chosen = do_tune(j)
            req = req.model_copy(update={k: chosen[k] for k in ("epochs", "lr", "mu")})
        else:
            req = req.model_copy(update={"lr": req.lr or rec["lr"], "mu": rec["mu"] if req.mu is None else req.mu})
        j.update(stage="training", epochs=req.epochs)
        t = time.time()
        new, losses = ws.train(S["start"], req.epochs, req.lr, req.mu, seed=len(S["log"]) + g["round"],
                               progress=lambda e, l: j["progress"].append({"epoch": e, "loss": l}),
                               noise=rec["noise"], weight_decay=rec["weight_decay"])
        secs = time.time() - t
        after = ws.evaluate(new, detail=True)
        delta = privatize(update_of(new, g), req.dp_clip, req.dp_noise, seed=len(S["log"]))
        S["trained"] = {"round": g["round"], "weights": new, "delta": delta, "losses": losses, "after": after,
                        "params": req.model_dump(), "seconds": round(secs, 2), "uploaded": False,
                        "delta_norm": M.norm(delta), "tuning": chosen}
        np.savez_compressed(ws.dir / "models" / f"local_round{g['round']:04d}.npz", **new)
        return {"after": {k: after.get(k) for k in KEEP}, "delta_norm": M.norm(delta)}

    def log_upload(tr: dict, before: dict, res: dict) -> None:
        p = tr["params"]
        S["log"].append({"round": tr["round"], "time": time.strftime("%H:%M:%S"),
                         "before": {k: before.get(k) for k in KEEP}, "after": {k: tr["after"].get(k) for k in KEEP},
                         "epochs": p["epochs"], "lr": p["lr"], "loss": tr["losses"][-1], "delta_norm": tr["delta_norm"],
                         "server": res})

    def do_secure_upload(tr: dict, before: dict) -> dict:
        """Secure aggregation: join the round's sum now; a background thread sends the masked update once the group is
        complete and joins again if the host has to restart the round."""
        host, g = S["host"], S["global"]
        S["secure"] = info = {"stage": "waiting", "error": None, "group": []}
        first = threading.Event()

        def tell(st):
            info.update(st, stage="sent" if st["submitted"] else "waiting")
            first.set()

        def alive():         # a second sign-in replaces S["host"]; that must not stop an update the group is waiting for
            return S["host"] is not None and S["trained"] is tr

        def work():
            try:
                merged = send_securely(ws, host, g, tr["delta"], before.get("auc"),
                                       None if tr.get("private") else tr["after"].get("auc"), tell,
                                       alive=alive, poll=min(1.0, AUTO_POLL))
                info["stage"] = "merged" if merged else "missed"
                if not merged and not alive() and not info.get("submitted"):
                    info["stage"] = "stopped"                       # signed out before the group was complete
                    tr["uploaded"] = False
            except Exception as e:
                info.update(stage="error", error=str(e))
                tr["uploaded"] = False                              # allow another try
            first.set()
        tr["uploaded"] = True
        threading.Thread(target=work, daemon=True).start()
        first.wait(30)
        if info["error"]:
            raise HTTPException(409, info["error"])
        ws.keep_own_layers(tr["weights"], g)
        S["me"] = host_call(host.me)
        res = {"accepted": True, "aggregated": False, "secure": True, "update_norm": tr["delta_norm"], "clipped": False,
               "pending": info.get("joined"), "min_clients": info.get("need")}
        if not any(x["round"] == tr["round"] and x["server"].get("secure") for x in S["log"]):
            log_upload(tr, before, res)
        return res

    def do_upload() -> dict:
        tr = S["trained"]
        before = {} if tr.get("private") else S["before"] or {}      # exact scores would leak past the budget
        if not tr.get("private") and ws.ledger.d["spent"]:
            ws.ledger.d["unprotected"] += 1
            ws.ledger.save()
        p = tr["params"]
        if S["global"].get("secure"):
            return do_secure_upload(tr, before)
        res = host_call(lambda: S["host"].upload(
            tr["round"], int(len(ws.data.x_train)), tr["delta"], train_loss=tr["losses"][-1], epochs=p["epochs"],
            lr=p["lr"], mu=p["mu"], train_seconds=None if tr.get("private") else tr["seconds"],
            dp=p["privacy"] if tr.get("private") else{"clip": p["dp_clip"], "noise": p["dp_noise"]} if p["dp_clip"] else None,
            metrics_before={k: before[k] for k in KEEP if k in before},
            metrics_after={k: tr["after"][k] for k in KEEP if k in tr["after"] and not tr.get("private")},
            data_source="synthetic" if ws.info.get("synthetic") else "real"))
        tr["uploaded"] = True
        ws.keep_own_layers(tr["weights"], S["global"])
        log_upload(tr, before, res)
        S["me"] = host_call(S["host"].me)
        return res

    @app.post("/api/model/download")
    def download():
        need("host", "log in first")
        return run_job("download", do_download)

    @app.post("/api/data/prepare")
    def prepare(force: bool = False):
        return run_job("prepare", lambda j: do_prepare(j, force))

    @app.post("/api/train")
    def train(req: TrainReq):
        need("global", "download the model first")
        need("data_summary", "prepare the local data first")
        if S["secure"] and S["secure"]["stage"] in ("waiting", "sent"):
            raise HTTPException(409, "your update is being combined with the others, wait until this round is merged")
        if req.dp_noise > 0 and not req.dp_clip:
            raise HTTPException(400, "DP noise needs a clip norm (the noise is scaled by it)")
        return run_job("train", lambda j: do_train(j, req))

    @app.post("/api/privacy")
    def privacy(req: PrivacyReq):
        """Switch protected training on or off. What was spent stays spent."""
        if S["secure"] and S["secure"]["stage"] in ("waiting", "sent"):
            raise HTTPException(409, "wait until this round is merged")
        if S["job"] and S["job"]["status"] == "running":
            raise HTTPException(409, "wait until the current step is finished")
        if not req.enabled:
            ws.ledger.off()
        else:
            need("global", "download the model first")
            need("data_summary", "prepare the local data first")
            if not S["global"].get("public_scale"):
                raise HTTPException(409, "the host has no public mean/std for this domain, so protected training is not possible")
            ep = recommended_local(S["global"].get("card"), S["global"].get("personal"))["epochs"]
            try:
                ws.ledger.plan(req.epsilon, req.rounds, len(ws.data.x_train), ep)
            except ValueError as e:
                raise HTTPException(400, str(e))
        if S["global"] and ws.data is not None:
            look()                                      # protected rounds use their own private layers
        if S["trained"] and not S["trained"]["uploaded"]:
            S["trained"] = None
        return privacy_state()

    @app.post("/api/upload")
    def upload():
        need("trained", "train locally first")
        if S["trained"]["uploaded"]:
            raise HTTPException(409, "this update was already uploaded")
        return do_upload()

    # ---- autopilot ----
    def auto_round(j) -> dict:
        """One whole round. Every step that is already done is skipped, so it also finishes a half-done manual round."""
        A = S["auto"]

        def stage(name, text):
            j["stage"] = name
            A.update(stage=name, message=text)
        if ws.data is None:
            stage("preparing", "Preparing your data on this machine")
            do_prepare(j)
        if not S["global"] or S["global"]["round"] != S["me"]["round"]:
            stage("downloading", "Downloading the shared model")
            do_download(j)
        tr = S["trained"]
        if not tr or tr["round"] != S["global"]["round"]:
            stage("training", "Choosing settings and training on your data")
            do_train(j, TrainReq(auto=True))
        stage("uploading", "Sending the weight update")
        return do_upload()

    def auto_loop(run_id: int):
        A, last, failures = S["auto"], 0.0, 0

        def alive():
            return A["enabled"] and A["run"] == run_id
        while alive():
            try:
                S["me"] = me = host_call(S["host"].me)
                busy = S["job"] and S["job"]["status"] == "running"
                # In a secure round the host only knows that we joined. If this portal is not (or no longer) taking care of
                # the masked update, e.g. after a restart, it has to pick the round up again.
                lost = me.get("secure") and (S["secure"] or {}).get("stage") not in ("waiting", "sent", "merged", "missed")
                if me["submitted_this_round"] and not lost:
                    left = max(0, me["min_clients"] - me["pending"])
                    A.update(stage="waiting", message=f"Update sent for round {me['round']}. Waiting for {left} more "
                                                      f"compan{'y' if left == 1 else 'ies'}")
                elif not busy and time.time() - last >= AUTO_GAP:
                    run_job("auto", auto_round, wait=True)
                    if S["job"]["status"] == "error":
                        raise RuntimeError(S["job"]["error"])
                    last, failures = time.time(), 0
                    A["done"] += 1
                    if A["rounds"] and A["done"] >= A["rounds"]:
                        A.update(enabled=False, stage="finished", message="Your update for this round was sent")
                        return
                elif not busy:
                    A.update(stage="waiting", message=f"Round {me['round']} starts in a few seconds")
            except Exception as e:
                if "privacy budget" in str(e):
                    A.update(enabled=False, stage="stopped", message="Autopilot stopped", error=str(e).removeprefix("BudgetError: "))
                    return
                failures += 1
                status = getattr(e, "status_code", None)
                if status in (401, 403) or failures >= 5:       # signed out, disabled, or it keeps failing: ask a person
                    text = "the host ended this session, please sign in again" if status == 401 else \
                        str(getattr(e, "detail", None) or e)
                    if alive():
                        A.update(enabled=False, stage="stopped", message="Autopilot stopped", error=text)
                    return
                A.update(stage="retrying", message="Something went wrong, trying again shortly")
            time.sleep(AUTO_POLL)

    @app.post("/api/autopilot")
    def autopilot(req: AutopilotReq):
        need("host", "log in first")
        A = S["auto"]
        with lock:
            A["run"] = A.get("run", 0) + 1            # ends an earlier loop, so two never run side by side
            A.update(enabled=req.enabled, rounds=req.rounds, done=0, error=None, stage="starting" if req.enabled else "off",
                     message="Starting" if req.enabled else "")
            run_id = A["run"]
        if req.enabled:
            threading.Thread(target=auto_loop, args=(run_id,), daemon=True).start()
        return A

    @app.get("/api/state")
    def state():
        if S["host"] is not None and time.time() - S.get("me_at", 0) > 3:   # keep round / progress info live
            S["me_at"] = time.time()
            try:
                S["me"] = S["host"].me()
            except Exception:
                pass
        g, tr = S["global"], S["trained"]
        return {"company": ws.info, "server": S["server"], "logged_in": S["host"] is not None, "me": S["me"],
                "global": {k: v for k, v in g.items() if k not in ("weights", "public_scale")} if g else None,
                "before": S["before"], "shared": S["shared"], "data": S["data_summary"],
                "trained": {k: v for k, v in tr.items() if k not in ("weights", "delta")} if tr else None,
                "log": S["log"], "auto": S["auto"], "tuned": S["tuned"], "secure": S["secure"], "privacy": privacy_state(), "job": S["job"] and {k: v for k, v in S["job"].items() if k != "result"}}

    @app.get("/", response_class=HTMLResponse)
    def page():
        return (STATIC / "company.html").read_text(encoding="utf-8")

    @app.get("/favicon.ico")
    def favicon():
        return Response(status_code=204)

    return app


def main():
    import uvicorn
    ap = argparse.ArgumentParser(description="Company portal (local)")
    ap.add_argument("--company-dir", help="this company's folder (company.json + raw/)")
    ap.add_argument("--port", type=int, default=8200)
    ap.add_argument("--server", help="address of the federation host (default: FED_HOST_URL or http://127.0.0.1:8100)")
    ap.add_argument("--multi", nargs="*", metavar="DIR=PORT",
                    help="one-laptop demo: serve several company portals from one process (separate state per company)")
    a = ap.parse_args()
    if not a.multi:
        if not a.company_dir:
            ap.error("--company-dir is required")
        uvicorn.run(create_company_app(a.company_dir, server=a.server, portal_url=f"http://127.0.0.1:{a.port}"), host="127.0.0.1", port=a.port, log_level="warning")
        return
    servers = []
    for spec in a.multi:
        folder, _, port = spec.rpartition("=")
        srv = uvicorn.Server(uvicorn.Config(
            create_company_app(folder, server=a.server, portal_url=f"http://127.0.0.1:{int(port)}"),
            host="127.0.0.1", port=int(port), log_level="warning"))
        srv.install_signal_handlers = lambda: None
        t = threading.Thread(target=srv.run, daemon=True)
        t.start()
        servers.append(t)
    print(f"serving {len(servers)} company portals", flush=True)
    try:
        while any(t.is_alive() for t in servers):
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
