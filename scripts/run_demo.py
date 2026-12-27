"""One-laptop demo: the host + every company portal, talking over real HTTP.

  python scripts/run_demo.py                  # host on :8100, company portals on :8201...
  python scripts/run_demo.py --reset          # wipe the host's state first (new passwords, back to round 0)
  python scripts/run_demo.py --warm 2         # run 2 federation rounds for every company before handing over
  python scripts/run_demo.py --domains healthcare_ecg industrial_pumps

Prerequisites: scripts/setup_data.py (data) and scripts/train_base_models.py (base models).
Credentials are written to data/demo_credentials.json (git-ignored) and printed. Ctrl-C stops everything.
For a real multi-machine run, start `python -m fedplatform.server` on the host (FED_HOST=0.0.0.0) and
`python -m fedplatform.company_app --company-dir <folder>` on each company machine.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fedplatform.datasets import DATA, company_dir  # noqa: E402
from fedplatform.registry import DOMAINS  # noqa: E402
from scripts.make_synthetic import synthetic_companies  # noqa: E402

HOST_DIR = DATA / "host"
CREDS = DATA / "demo_credentials.json"


def wait(url: str, proc: subprocess.Popen, tries: int = 120):
    for _ in range(tries):
        if proc.poll() is not None:
            raise SystemExit(f"process exited early (code {proc.returncode}) while waiting for {url}")
        try:
            httpx.get(url, timeout=1)
            return
        except Exception:
            time.sleep(0.5)
    raise SystemExit(f"timed out waiting for {url}")


def poll_job(c: httpx.Client, timeout: float = 900):
    t = time.time()
    while time.time() - t < timeout:
        j = c.get("/api/state").json()["job"]
        if j and j["status"] != "running":
            if j["status"] == "error":
                raise RuntimeError(j["error"])
            return
        time.sleep(0.3)
    raise TimeoutError("job did not finish")


def _stop_on_signals() -> None:
    """Ctrl-C and `kill` both stop the demo cleanly (also when started from a script that ignores Ctrl-C)."""
    import signal

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, stop)


def main():
    _stop_on_signals()
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="*", default=list(DOMAINS))
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--warm", type=int, default=0)
    ap.add_argument("--host-port", type=int, default=8100)
    ap.add_argument("--first-company-port", type=int, default=8201)
    ap.add_argument("--no-synthetic", action="store_true", help="leave out the synthetic demo sites")
    ap.add_argument("--live", action="store_true", help="keep running federation rounds automatically (scripts/live_demo.py)")
    ap.add_argument("--manual", nargs="*", default=[], help="with --live: companies you will drive by hand in their portal")
    a = ap.parse_args()
    companies = [(cid, d) for d in a.domains for cid in DOMAINS[d]["companies"]
                 if (company_dir(cid) / "company.json").exists()]
    synth = {c["company_id"]: c for c in synthetic_companies() if c["domain"] in a.domains and not a.no_synthetic}
    companies += [(cid, c["domain"]) for cid, c in synth.items()]
    companies.sort(key=lambda x: list(a.domains).index(x[1]))
    missing = [cid for d in a.domains for cid in DOMAINS[d]["companies"] if not (company_dir(cid) / "company.json").exists()]
    if missing:
        print(f"skipping companies without data (run scripts/setup_data.py): {missing}")
    if not companies:
        raise SystemExit("no company data found - run scripts/setup_data.py first")
    if a.reset:
        shutil.rmtree(HOST_DIR, ignore_errors=True)
        CREDS.unlink(missing_ok=True)
    creds = json.loads(CREDS.read_text()) if CREDS.exists() else {}
    host_pw = creds.get("__host__") or secrets.token_urlsafe(9)
    creds["__host__"] = host_pw
    cfg = {d: {"min_clients": sum(1 for _, dd in companies if dd == d)} for d in a.domains}
    ports = {cid: a.first_company_port + i for i, (cid, _) in enumerate(companies)}
    env = {**os.environ, "PYTHONPATH": str(ROOT), "FED_ADMIN_PASSWORD": host_pw, "FED_PORT": str(a.host_port),
           "FED_DATA_DIR": str(HOST_DIR), "FED_HOST_URL": f"http://127.0.0.1:{a.host_port}", "FED_DOMAIN_CFG": json.dumps(cfg),
           "FED_DEMO_PORTALS": json.dumps({cid: f"http://127.0.0.1:{p}" for cid, p in ports.items()})}
    procs = []
    try:
        host = subprocess.Popen([sys.executable, "-m", "fedplatform.server"], cwd=ROOT, env=env)
        procs.append(host)
        url = f"http://127.0.0.1:{a.host_port}"
        wait(url + "/api/public/ping", host)
        h = httpx.Client(base_url=url, timeout=60)
        tok = h.post("/api/admin/login", json={"password": host_pw}).json()["token"]
        h.headers["Authorization"] = f"Bearer {tok}"
        known = {c["company_id"] for c in h.get("/api/admin/overview").json()["companies"]}
        for cid, d in companies:
            if cid not in known or cid not in creds:
                if cid in known:
                    pw = h.post(f"/api/admin/companies/{cid}/reset-password").json()["password"]
                else:
                    name = synth[cid]["name"] if cid in synth else DOMAINS[d]["companies"][cid]["name"]
                    r = h.post("/api/admin/companies", json={"name": name, "domain": d, "company_id": cid,
                                                             "synthetic": cid in synth})
                    r.raise_for_status()
                    pw = r.json()["password"]
                creds[cid] = pw
        CREDS.write_text(json.dumps(creds, indent=1))
        for d in a.domains:              # a round needs every company of the domain (real + synthetic)
            h.post(f"/api/admin/domains/{d}/config", json={"min_clients": sum(1 for _, dd in companies if dd == d)})
        comp = subprocess.Popen([sys.executable, "-m", "fedplatform.company_app", "--multi",
                                 *[f"{company_dir(cid)}={ports[cid]}" for cid, _ in companies]], cwd=ROOT, env=env)
        procs.append(comp)
        for cid, _ in companies:
            wait(f"http://127.0.0.1:{ports[cid]}/api/state", comp)
        if a.warm:
            clients = {cid: httpx.Client(base_url=f"http://127.0.0.1:{ports[cid]}", timeout=600) for cid, _ in companies}
            for cid, c in clients.items():
                c.post("/api/login", json={"server": url, "company_id": cid, "password": creds[cid]}).raise_for_status()
                c.post("/api/data/prepare").raise_for_status()
                poll_job(c)
            for r in range(a.warm):
                for cid, c in clients.items():
                    c.post("/api/model/download").raise_for_status(); poll_job(c)
                    c.post("/api/train", json={"epochs": 3}).raise_for_status(); poll_job(c)
                    res = c.post("/api/upload")
                    res.raise_for_status()
                    st = c.get("/api/state").json()
                    print(f"warm round {r}: {cid:18s} global AUC {st['before'].get('auc', float('nan')):.3f} -> "
                          f"local {st['trained']['after'].get('auc', float('nan')):.3f}  "
                          f"{'(aggregated)' if res.json()['aggregated'] else ''}", flush=True)
        print("\n" + "=" * 78)
        print(f"HOST dashboard   {url}      host password: {host_pw}")
        print("-" * 78)
        for cid, d in companies:
            print(f"{d:17s} {cid:18s} http://127.0.0.1:{ports[cid]}   password: {creds[cid]}")
        print("=" * 78)
        print(f"Credentials saved in {CREDS}. Each company portal: sign in (id is pre-filled) -> download model -> "
              f"prepare data -> train -> upload. A domain aggregates once all its companies uploaded "
              f"(change 'min companies per round' on the host's domain page). Ctrl-C stops everything.", flush=True)
        if a.live:
            procs.append(subprocess.Popen([sys.executable, "scripts/live_demo.py", "--forever", "--manual", *a.manual],
                                          cwd=ROOT, env=env))
        while all(p.poll() is None for p in procs):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    main()
