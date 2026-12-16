"""Company-side local app. Run it on the COMPANY's machine (default 127.0.0.1:8200).

The CSV is read by this local process only. The only thing sent to the coordinator is the weight delta
plus a sample count, via FedClient. Open http://127.0.0.1:8200 in a browser on the same machine.
"""
from __future__ import annotations

import io
import time
from typing import Literal

import httpx
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import adapters
from .client import FedClient, LocalData, evaluate
from .domains import WINDOW
from .server import PLATFORM_UI, mount_ui


class ConnectReq(BaseModel):
    server: str = Field(..., min_length=1)
    key: str = Field(..., min_length=1)


class PrepareReq(BaseModel):
    mapping: dict[str, str | None] = {}
    mode: Literal["timeseries", "features"] = "timeseries"
    label_col: str | None = None
    time_col: str | None = None
    window: int = Field(WINDOW, ge=10, le=1000)  # slope/std need several samples per window


class RoundReq(BaseModel):
    epochs: int = Field(5, ge=1, le=50)
    lr: float = Field(3e-3, gt=0, le=0.1)  # measured: converges faster than 1e-3 on the synthetic cohorts
    mu: float = Field(0.0, ge=0, le=10)
    dp_clip: float | None = Field(None, gt=0, le=1000)
    dp_noise: float = Field(0.0, ge=0, le=10)


def create_company_app(http=None) -> FastAPI:
    """`http` lets tests inject a client; normally one is built from the server URL on connect."""
    injected = http is not None
    S: dict = {"http": http, "key": None, "server": None, "info": None, "df": None, "filename": None,
               "client": None, "data": None, "report": None, "log": [], "evals": []}
    app = FastAPI(title="Company federated client (local)")

    def need(k, msg):
        if S[k] is None:
            raise HTTPException(409, msg)

    def server_call(fn):
        try:
            return fn()
        except httpx.HTTPStatusError as e:
            try:
                detail = e.response.json().get("detail", e.response.text)
            except Exception:
                detail = e.response.text
            raise HTTPException(e.response.status_code, f"coordinator: {detail}")
        except httpx.TransportError as e:
            raise HTTPException(502, f"cannot reach coordinator: {e}")

    @app.post("/api/connect")
    def connect(req: ConnectReq):
        if not injected:
            S["http"] = httpx.Client(base_url=req.server.rstrip("/"), timeout=120)
        S["key"] = req.key
        probe = FedClient("", req.key, LocalData(np.zeros((20, 1)), np.zeros(20, dtype=int)), http=S["http"])
        info = server_call(probe.fetch)
        cohort = info["cohort"]
        if S["info"] is None or S["info"]["cohort"] != cohort or S["server"] != req.server:
            # Different federation or cohort: earlier data, report and round log no longer apply.
            S.update(df=None, filename=None, data=None, report=None, log=[], evals=[])
        S["server"] = req.server.rstrip("/")
        S["info"] = {"cohort": cohort, "round": info["round"], "n_features": len(info["features"]),
                     "channels": adapters.channels_for(cohort), "window": WINDOW}
        S["client"] = FedClient("", req.key, S["data"], http=S["http"]) if S["data"] is not None else None
        return S["info"]

    @app.post("/api/upload")
    async def upload(request: Request, filename: str = "upload.csv"):  # raw CSV body: no multipart dependency
        need("info", "connect first")
        body = await request.body()
        if not body:
            raise HTTPException(400, "empty upload: choose a CSV file")
        try:
            df = pd.read_csv(io.BytesIO(body))
        except Exception as e:
            raise HTTPException(400, f"could not parse CSV: {e}")
        if df.empty:
            raise HTTPException(400, "the CSV has no data rows")
        # New file: the previous preparation report no longer describes the loaded data.
        S.update(df=df, filename=filename, client=None, data=None, report=None)
        ch = S["info"]["channels"]
        return {"filename": filename, "rows": len(df), "columns": list(df.columns),
                "suggested_mapping": adapters.suggest_mapping(ch, list(df.columns)) if ch else None,
                "mode": "timeseries" if ch else "features",
                "preview": df.head(5).round(4).astype(str).to_dict("records")}

    @app.post("/api/prepare")
    def prepare(req: PrepareReq):
        need("df", "upload a CSV first")
        cohort = S["info"]["cohort"]
        try:
            if req.mode == "timeseries":
                x, y, rep = adapters.from_timeseries(S["df"], cohort, req.mapping, req.window,
                                                     req.label_col or None, req.time_col or None)
            else:
                x, y, rep = adapters.from_features(S["df"], cohort, req.label_col or None)
        except adapters.AdapterError as e:
            raise HTTPException(400, str(e))
        n_benign = int((y == 0).sum())
        if n_benign < 50:
            raise HTTPException(400, f"only {n_benign} normal windows; need at least 50 to train")
        data = LocalData(x, y)
        S["data"], S["report"] = data, {**rep, "benign_windows": n_benign,
                                         "train_windows": int(len(data.train_idx)),
                                         "features": int(x.shape[1])}
        S["client"] = FedClient("", S["key"], data, http=S["http"])
        return S["report"]

    @app.post("/api/round")
    def run_round(req: RoundReq):
        need("client", "prepare the data first")
        rec = server_call(lambda: S["client"].participate(
            epochs=req.epochs, lr=req.lr, mu=req.mu, seed=len(S["log"]), dp_clip=req.dp_clip, dp_noise=req.dp_noise))
        S["log"].append(rec)
        return rec

    @app.post("/api/evaluate")
    def evaluate_global():
        """Download the current global model and score it on this company's held-out data (no training/upload)."""
        need("client", "prepare the data first")
        info = server_call(S["client"].fetch)
        rec = {"round": info["round"], "time": time.strftime("%H:%M:%S"), "eval": evaluate(info["weights"], S["data"])}
        S["evals"].append(rec)
        return rec

    @app.get("/api/federation")
    def federation():
        """Live cohort position from the coordinator, for the page's status badge (no training, no upload)."""
        need("info", "connect first")
        probe = FedClient("", S["key"], None, http=S["http"])
        info = server_call(probe.fetch)
        S["info"]["round"] = info["round"]
        return {"cohort": info["cohort"], "round": info["round"],
                "submitted_this_round": info["submitted_this_round"]}

    @app.get("/api/state")
    def state():
        return {"info": S["info"], "server": S["server"], "filename": S["filename"], "report": S["report"],
                "log": S["log"], "evals": S["evals"][-20:]}

    @app.get("/", response_class=HTMLResponse)
    def page():
        return (PLATFORM_UI / "company.html").read_text(encoding="utf-8")

    mount_ui(app)
    return app


def main():
    import os

    import uvicorn
    uvicorn.run(create_company_app(), host="127.0.0.1", port=int(os.environ.get("COMPANY_PORT", "8200")))


if __name__ == "__main__":
    main()
