"""One-laptop showcase: coordinator + several company apps, each pre-loaded with its own SYNTHETIC data.

  python scripts/local_showcase.py            # then open the printed URLs
  python scripts/local_showcase.py --warm 3   # also run 3 federated rounds first so history is visible

Everything still goes over real HTTP between separate processes. Ctrl-C stops all of them.
Companies: 3 cold-chain (cohort needs all 3 to aggregate) + 2 factories (cohort of 2).
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.make_sample_csv import VENDOR  # noqa: E402

COMPANIES = [("ColdChain-A", "cold_chain", 1), ("ColdChain-B", "cold_chain", 2), ("ColdChain-C", "cold_chain", 3),
             ("Factory-A", "manufacturing", 1), ("Factory-B", "manufacturing", 2)]
ADMIN, COORD_PORT, BASE_PORT = "showcase-admin", 8100, 8201


def wait(url, tries=60):
    for _ in range(tries):
        try:
            httpx.get(url, timeout=1)
            return
        except Exception:
            time.sleep(0.5)
    raise SystemExit(f"timed out waiting for {url}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warm", type=int, default=0, help="federated rounds to run before handing over")
    a = ap.parse_args()
    work = ROOT / "showcase_data"
    shutil.rmtree(work, ignore_errors=True)
    (work / "csv").mkdir(parents=True)
    procs = []
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    try:
        procs.append(subprocess.Popen([sys.executable, "-m", "fedplatform.server"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      env={**env, "FED_ADMIN_TOKEN": ADMIN, "FED_PORT": str(COORD_PORT),
                                           "FED_COHORT_CFG": '{"cold_chain": {"min_clients": 3}, "manufacturing": {"min_clients": 2}}', "FED_DATA_DIR": str(work / "coordinator")}))
        coord = f"http://127.0.0.1:{COORD_PORT}"
        wait(coord + "/public/status")
        apps = []
        for i, (name, dom, seed) in enumerate(COMPANIES):
            csv = work / "csv" / f"{name}.csv"
            subprocess.run([sys.executable, str(ROOT / "scripts" / "make_sample_csv.py"), dom, str(seed), str(csv)], check=True,
                           stdout=subprocess.DEVNULL, env=env)
            key = httpx.post(f"{coord}/admin/register", headers={"X-Admin-Token": ADMIN},
                             json={"company": name, "cohort": dom}).json()["api_key"]
            port = BASE_PORT + i
            procs.append(subprocess.Popen([sys.executable, "-m", "fedplatform.company_app"], cwd=ROOT, env={**env, "COMPANY_PORT": str(port)},
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            url = f"http://127.0.0.1:{port}"
            wait(url + "/api/state")
            c = httpx.Client(base_url=url, timeout=300)
            c.post("/api/connect", json={"server": coord, "key": key}).raise_for_status()
            up = c.post(f"/api/upload?filename={name}.csv", content=csv.read_bytes()).json()
            r = c.post("/api/prepare", json={"mapping": up["suggested_mapping"], "label_col": "is_anomaly", "time_col": "timestamp"})
            r.raise_for_status()
            apps.append((name, dom, url, c))
        for r in range(a.warm):
            for name, dom, url, c in apps:
                rec = c.post("/api/round", json={}).json()
                print(f"warm round {r}: {name:12s} global-model AUC before training "
                      f"{rec['global_model_eval'].get('auc', float('nan')):.3f}")
        print("\nCoordinator dashboard:", coord)
        for name, dom, url, _ in apps:
            print(f"  {name:12s} ({dom:13s}) {url}")
        print("\nIn each company tab press 'Run one round'. Ctrl-C to stop everything.")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    main()
