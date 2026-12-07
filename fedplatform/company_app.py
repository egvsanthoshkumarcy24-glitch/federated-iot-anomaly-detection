"""Company-side local app. Run it on the COMPANY's machine (default 127.0.0.1:8200).

The CSV is read by this local process only. The only thing sent to the coordinator is the weight delta
plus a sample count, via FedClient. Open http://127.0.0.1:8200 in a browser on the same machine.
"""
from __future__ import annotations

import io

import httpx
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from . import adapters
from .client import FedClient, LocalData, evaluate
from .domains import COHORT_SCHEMAS, WINDOW


class ConnectReq(BaseModel):
    server: str
    key: str


class PrepareReq(BaseModel):
    mapping: dict[str, str | None] = {}
    mode: str = "timeseries"  # or "features"
    label_col: str | None = None
    time_col: str | None = None
    window: int = WINDOW


class RoundReq(BaseModel):
    epochs: int = 5
    lr: float = 3e-3  # measured: converges faster than 1e-3 on the synthetic cohorts
    mu: float = 0.0
    dp_clip: float | None = None
    dp_noise: float = 0.0


def create_company_app(http=None) -> FastAPI:
    """`http` lets tests inject a client; normally one is built from the server URL on connect."""
    injected = http is not None
    S: dict = {"http": http, "key": None, "info": None, "df": None, "filename": None, "client": None,
               "data": None, "report": None, "log": []}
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
        S["info"] = {"cohort": cohort, "round": info["round"], "n_features": len(info["features"]),
                     "channels": adapters.channels_for(cohort), "window": WINDOW}
        S["client"] = None
        return S["info"]

    @app.post("/api/upload")
    async def upload(request: Request, filename: str = "upload.csv"):  # raw CSV body: no multipart dependency
        need("info", "connect first")
        try:
            df = pd.read_csv(io.BytesIO(await request.body()))
        except Exception as e:
            raise HTTPException(400, f"could not parse CSV: {e}")
        S.update(df=df, filename=filename, client=None, data=None)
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
        return {"round": info["round"], "eval": evaluate(info["weights"], S["data"])}

    @app.get("/api/state")
    def state():
        return {"info": S["info"], "filename": S["filename"], "report": S["report"], "log": S["log"]}

    @app.get("/", response_class=HTMLResponse)
    def page():
        return PAGE

    return app


PAGE = r"""<!doctype html><meta charset=utf-8><title>Company federated client</title>
<style>body{font:14px system-ui;margin:2rem auto;max-width:860px;color:#222}section{border:1px solid #ddd;border-radius:8px;padding:1rem;margin:1rem 0}
h2{margin:0 0 .5rem;font-size:16px}input,select,button{font:inherit;padding:4px 8px;margin:2px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:3px 8px;text-align:left}
.ok{color:#080}.err{color:#b00}.k{color:#666}.banner{background:#eef6ee;border:1px solid #bcd9bc;padding:.5rem 1rem;border-radius:6px}</style>
<h1>Company federated client</h1>
<div class=banner>Runs on <b>your</b> machine. Your CSV is read by this local process only. The coordinator receives
only a weight update and a row count - never your data, scaler or alert threshold.</div>
<section><h2>1. Connect</h2><input id=srv placeholder="Coordinator URL" value="http://127.0.0.1:8100" size=28>
<input id=key placeholder="API key" size=34 type=password><button onclick=connect()>Connect</button><div id=c1></div></section>
<section id=s2 style=display:none><h2>2. Load your data</h2><input type=file id=f accept=.csv><button onclick=upload()>Read CSV</button>
<div id=map></div><div id=c2></div></section>
<section id=s3 style=display:none><h2>3. Train with the federation</h2>
Local epochs <input id=ep type=number value=5 min=1 max=20 style=width:60px>
Clip norm <input id=clip placeholder="off" style=width:60px> Noise mult <input id=noise value=0 style=width:60px>
<button onclick=round()>Run one round</button><button onclick=evalg()>Evaluate current global model</button>
<div id=c3></div><table id=log></table></section>
<script>
let INFO=null,UP=null;const $=id=>document.getElementById(id);
async function api(p,b,raw){const r=await fetch(p,raw?{method:'POST',body:raw}:b===undefined?{}:{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(b)});
const j=await r.json();if(!r.ok)throw new Error(j.detail||r.statusText);return j}
function msg(id,t,ok){$(id).innerHTML=`<p class=${ok?'ok':'err'}>${t}</p>`}
async function connect(){try{INFO=await api('/api/connect',{server:$('srv').value,key:$('key').value});
msg('c1',`Connected. Cohort <b>${INFO.cohort}</b>, global round ${INFO.round}, ${INFO.n_features} features.`,1);$('s2').style.display=''}catch(e){msg('c1',e.message)}}
async function upload(){try{const f=$('f').files[0];UP=await api('/api/upload?filename='+encodeURIComponent(f.name),undefined,f);
let h=`<p>${UP.filename}: ${UP.rows} rows.</p>`;const opts=['',...UP.columns].map(c=>`<option>${c}</option>`).join('');
if(UP.mode=='timeseries'){h+='<p>Map each platform channel to one of your columns:</p><table>';
for(const ch of INFO.channels)h+=`<tr><td>${ch}</td><td><select id=m_${ch}>${opts}</select></td></tr>`;h+='</table>';
h+=`<p>Time column (optional) <select id=tc>${opts}</select> Window size <input id=win type=number value=${INFO.window} style=width:60px></p>`}
else h+='<p class=k>This cohort takes precomputed feature vectors (matched by name, else by position).</p>';
h+=`<p>Anomaly label column (optional; 0=normal, 1=anomaly; used only for local evaluation) <select id=lc>${opts}</select></p><button onclick=prepare()>Prepare data</button>`;
$('map').innerHTML=h;if(UP.suggested_mapping)for(const[ch,c]of Object.entries(UP.suggested_mapping))if(c)$('m_'+ch).value=c;
const g=UP.columns.find(c=>/anom|label/i.test(c));if(g)$('lc').value=g;msg('c2','')}catch(e){msg('c2',e.message)}}
async function prepare(){try{const mapping={};if(UP.mode=='timeseries')for(const ch of INFO.channels)mapping[ch]=$('m_'+ch).value;
const r=await api('/api/prepare',{mapping,mode:UP.mode,label_col:$('lc').value,time_col:UP.mode=='timeseries'?$('tc').value:'',window:UP.mode=='timeseries'?+$('win').value:INFO.window});
msg('c2',`Ready: ${r.windows_used} windows (${r.benign_windows} normal, ${r.train_windows} used to train)${r.anomalous_windows!=null?', '+r.anomalous_windows+' anomalous for local evaluation':''}.`,1);$('s3').style.display=''}catch(e){msg('c2',e.message)}}
function fmt(e){return e.auc!=null?`AUC ${e.auc.toFixed(3)}, recall ${e.recall.toFixed(3)}, FPR ${e.fpr.toFixed(3)}`:`FPR ${e.fpr.toFixed(3)} (no labelled anomalies)`}
async function round(){try{const cl=$('clip').value;const r=await api('/api/round',{epochs:+$('ep').value,dp_clip:cl?+cl:null,dp_noise:+$('noise').value});
msg('c3',r.server.aggregated?`Round ${r.round} done - federation aggregated, now at round ${r.server.new_round}.`:`Update for round ${r.round} sent. Waiting for other companies in your cohort; run again after they submit.`,1);refresh()}catch(e){msg('c3',e.message)}}
async function evalg(){try{const r=await api('/api/evaluate',{});msg('c3',`Global model round ${r.round} on your held-out data: ${fmt(r.eval)}`,1)}catch(e){msg('c3',e.message)}}
async function refresh(){const s=await api('/api/state');$('log').innerHTML='<tr><th>round</th><th>global model before training (local eval)</th><th>update norm</th><th>aggregated</th></tr>'+
s.log.map(r=>`<tr><td>${r.round}</td><td>${fmt(r.global_model_eval)}</td><td>${r.update_norm.toFixed(3)}</td><td>${r.server.aggregated}</td></tr>`).join('')}
async function init(){const s=await api('/api/state');if(!s.info)return;INFO=s.info;
msg('c1',`Connected. Cohort <b>${INFO.cohort}</b>, ${INFO.n_features} features.`,1);$('s2').style.display='';
if(s.report){const r=s.report;msg('c2',`Data ready (${s.filename}): ${r.windows_used} windows (${r.benign_windows} normal, ${r.train_windows} used to train)${r.anomalous_windows!=null?', '+r.anomalous_windows+' anomalous for local evaluation':''}.`,1);$('s3').style.display='';refresh()}}
init()
</script>"""


def main():
    import os

    import uvicorn
    uvicorn.run(create_company_app(), host="127.0.0.1", port=int(os.environ.get("COMPANY_PORT", "8200")))


if __name__ == "__main__":
    main()
