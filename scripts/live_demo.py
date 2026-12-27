"""Live demo driver: companies run federation rounds by themselves while you watch the host dashboard.

Start the demo first (python scripts/run_demo.py), then in another terminal:

  python scripts/live_demo.py                        # 3 rounds in every domain
  python scripts/live_demo.py --forever              # keep going until Ctrl-C
  python scripts/live_demo.py --manual st-marys      # leave St Mary's to you: each ECG round waits for your upload
  python scripts/live_demo.py --domains industrial_pumps --pace 2

It drives each company's own portal over HTTP, exactly like clicking its buttons: sign in -> prepare data (synthetic
sites generate a new batch every round) -> download the global model -> train locally -> upload the weight update.
The host merges a round once all of the domain's companies have uploaded. Open portals update live as well.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fedplatform.datasets import DATA  # noqa: E402

CREDS = DATA / "demo_credentials.json"
print_lock = threading.Lock()


def say(*a):
    with print_lock:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


def wait_job(c: httpx.Client, timeout: float = 900) -> dict:
    t = time.time()
    while time.time() - t < timeout:
        st = c.get("/api/state").json()
        j = st["job"]
        if not j or j["status"] != "running":
            if j and j["status"] == "error":
                raise RuntimeError(j["error"])
            return st
        time.sleep(0.4)
    raise TimeoutError("portal job did not finish")


def company_round(cid: str, url: str, host: str, pw: str, pace: float) -> str:
    c = httpx.Client(base_url=url, timeout=120)
    raw_post = c.post

    def post(path, **kw):        # a portal answers 409 while a job runs: wait, then retry
        for _ in range(5):
            r = raw_post(path, **kw)
            if r.status_code == 401 and path != "/api/login":
                raw_post("/api/login", json={"server": host, "company_id": cid, "password": pw}).raise_for_status()
                continue
            if r.status_code != 409 or path == "/api/upload":
                return r
            detail = r.json().get("detail", "")
            if "log in" in detail:
                raw_post("/api/login", json={"server": host, "company_id": cid, "password": pw}).raise_for_status()
            else:
                time.sleep(1)
                wait_job(c)
        return r
    c.post = post
    c.post("/api/login", json={"server": host, "company_id": cid, "password": pw}).raise_for_status()   # keeps the portal's work
    st = c.get("/api/state").json()
    if st["auto"]["enabled"]:
        return "on autopilot: the portal takes part by itself"
    if st["me"] and st["me"]["submitted_this_round"]:
        return "already submitted"
    syn = bool(st["company"].get("synthetic"))
    if syn or not st["data"]:
        c.post("/api/data/prepare" + ("?force=true" if syn else "")).raise_for_status()
        wait_job(c)
        time.sleep(pace / 2)
    c.post("/api/model/download").raise_for_status()
    st = wait_job(c)
    time.sleep(pace / 2)
    rl = {**((st["global"] or {}).get("card") or {}).get("recommended_local", {}), **(st["company"].get("train_defaults") or {})}
    c.post("/api/train", json={k: rl[k] for k in ("epochs", "lr", "mu") if rl.get(k) is not None}).raise_for_status()
    st = wait_job(c)
    time.sleep(pace)
    r = c.post("/api/upload")
    if r.status_code == 409:
        return "stale (round moved on); will retry"
    r.raise_for_status()
    res = r.json()
    b, a = (st["before"] or {}).get("auc"), (st["trained"]["after"] or {}).get("auc")
    return (f"AUC {b:.3f} -> {a:.3f} after local training, uploaded "
            f"({res['pending']}/{res['min_clients']}{', ROUND MERGED' if res.get('aggregated') else ''})")


def run_domain(d: str, members: list[dict], host: str, creds: dict, a, h: httpx.Client, stop: threading.Event):
    auto = [m for m in members if m["company_id"] not in a.manual and m.get("portal_url")]
    manual = [m["company_id"] for m in members if m["company_id"] in a.manual]
    done = 0
    time.sleep(random.uniform(0, a.pace * 3))          # stagger the domains so activity is spread out
    while not stop.is_set() and (a.forever or done < a.rounds):
        r0 = h.get(f"/api/admin/domains/{d}").json()["round"]
        for m in random.sample(auto, len(auto)):
            if stop.is_set():
                return
            try:
                say(f"[{d}] {m['name']}: {company_round(m['company_id'], m['portal_url'], host, creds[m['company_id']], a.pace)}")
            except Exception as e:
                say(f"[{d}] {m['name']}: error: {e}")
            time.sleep(a.pace)
        if manual:
            say(f"[{d}] round {r0}: waiting for {', '.join(manual)} to upload from the portal")
        t = time.time()
        while not stop.is_set() and h.get(f"/api/admin/domains/{d}").json()["round"] == r0:
            if not manual and time.time() - t > 60:
                break
            time.sleep(1)
        info = h.get(f"/api/admin/domains/{d}").json()
        if info["round"] > r0:
            last = info["history"][-1]
            g = last.get("gate") or {}
            say(f"[{d}] round {r0} merged -> {'PUBLISHED' if g.get('accepted', True) else 'REJECTED by the validation gate'}"
                f" (validation AUC {((g.get('candidate') or {}).get('auc') or float('nan')):.4f})")
            done += 1
        time.sleep(a.gap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://127.0.0.1:8100")
    ap.add_argument("--domains", nargs="*")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--forever", action="store_true")
    ap.add_argument("--manual", nargs="*", default=[])
    ap.add_argument("--pace", type=float, default=1.5, help="seconds between steps (slower = easier to follow)")
    ap.add_argument("--gap", type=float, default=6, help="seconds between rounds")
    a = ap.parse_args()
    creds = json.loads(CREDS.read_text())
    h = httpx.Client(base_url=a.host, timeout=60)
    for _ in range(60):
        try:
            tok = h.post("/api/admin/login", json={"password": creds["__host__"]}).json()["token"]
            break
        except Exception:
            time.sleep(1)
    h.headers["Authorization"] = f"Bearer {tok}"
    ov = h.get("/api/admin/overview").json()
    doms = a.domains or list(ov["domains"])
    stop = threading.Event()
    threads = []
    for d in doms:
        members = [m for m in ov["companies"] if m["domain"] == d and m["company_id"] in creds and not m["disabled"]]
        hd = httpx.Client(base_url=a.host, timeout=60, headers=dict(h.headers))
        t = threading.Thread(target=run_domain, args=(d, members, a.host, creds, a, hd, stop), daemon=True)
        t.start()
        threads.append(t)
    say(f"live demo running in {len(doms)} domain(s); watch {a.host}  (Ctrl-C to stop)")
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(0.5)
    except KeyboardInterrupt:
        stop.set()
        say("stopping")


if __name__ == "__main__":
    main()
