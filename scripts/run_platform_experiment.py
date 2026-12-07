"""End-to-end experiment through the REAL server/client HTTP boundary on SYNTHETIC multi-domain data.

Compares, per company (AUC on its own held-out benign + anomaly windows):
  random   - the untrained base model the server hands out at round 0
  local    - company trains alone, same total epochs
  cohort   - federated model of same-domain companies (the platform's design)
  mixed    - ONE federated model forced across both domains ("universal" slots)
and a late-joiner onboarding test (global model with zero local training vs tiny-data local-only).
"""
from __future__ import annotations

import json
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedplatform import model as M  # noqa: E402
from fedplatform.client import FedClient, LocalData, evaluate  # noqa: E402
from fedplatform.domains import COHORT_SCHEMAS, generate  # noqa: E402
from fedplatform.server import create_app  # noqa: E402

COMPANIES = [  # (name, domain, company_seed)
    ("ColdChain-A", "cold_chain", 1), ("ColdChain-B", "cold_chain", 2), ("ColdChain-C", "cold_chain", 3),
    ("Factory-A", "manufacturing", 1), ("Factory-B", "manufacturing", 2),
]
ROUNDS, EPOCHS = 15, 3


def start(cfg):
    tmp = tempfile.mkdtemp()
    app = create_app(tmp, admin_token="admin", cohort_cfg=cfg)
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    while not srv.started:
        time.sleep(0.05)
    return srv, f"http://127.0.0.1:{port}"


def register(base, name, cohort):
    r = httpx.post(f"{base}/admin/register", headers={"X-Admin-Token": "admin"}, json={"company": name, "cohort": cohort})
    r.raise_for_status()
    return r.json()["api_key"]


def run_federation(members, cohort_of, seed, mu=0.0):
    """members: list of (name, LocalData). cohort_of(name)->cohort. Returns {name: eval of final global}, base url handles."""
    cohorts = {}
    for n, _ in members:
        cohorts.setdefault(cohort_of(n), []).append(n)
    srv, base = start({c: {"min_clients": len(v)} for c, v in cohorts.items()})
    clients = {n: FedClient(base, register(base, n, cohort_of(n)), d) for n, d in members}
    for _ in range(ROUNDS):
        for n, c in clients.items():
            c.participate(epochs=EPOCHS, mu=mu, seed=seed)
    final = {n: evaluate(c.fetch()["weights"], c.data) for n, c in clients.items()}
    return final, base, clients, srv


def one_seed(seed):
    data = {}
    for name, dom, cs in COMPANIES:
        x, y, _ = generate(dom, 1500, 400, cs, data_seed=seed)
        data[name] = (dom, LocalData(x, y, seed=seed))
    members = [(n, d[1]) for n, d in data.items()]
    out = {"random": {}, "local": {}, "cohort": {}, "mixed": {}}
    cohort_final, base, clients, srv = run_federation(members, lambda n: data[n][0], seed)
    out["cohort"] = {n: v["auc"] for n, v in cohort_final.items()}
    for n, c in clients.items():
        init = M.init_weights(len(COHORT_SCHEMAS[data[n][0]]), 32, 8, 1234)
        out["random"][n] = evaluate(init, c.data)["auc"]
        out["local"][n] = c.local_only_baseline(init, ROUNDS * EPOCHS, seed)["auc"]
    # late joiner: new cold-chain company with only 150 benign windows
    x, y, _ = generate("cold_chain", 200, 400, 9, data_seed=seed)
    d = LocalData(x, y, seed=seed)
    d.train_idx = d.train_idx[:100]
    newc = FedClient(base, register(base, "ColdChain-NEW", "cold_chain"), d)
    glob = evaluate(newc.fetch()["weights"], d)["auc"]
    init = M.init_weights(len(COHORT_SCHEMAS["cold_chain"]), 32, 8, 1234)
    loc = newc.local_only_baseline(init, ROUNDS * EPOCHS, seed)["auc"]
    srv.should_exit = True
    mixed_final, _, _, srv2 = run_federation(members, lambda n: "universal", seed)
    out["mixed"] = {n: v["auc"] for n, v in mixed_final.items()}
    srv2.should_exit = True
    out["onboarding"] = {"global_zero_training": glob, "local_only_100_rows": loc}
    return out


def main(seeds=(0, 1, 2)):
    runs = [one_seed(s) for s in seeds]
    names = [c[0] for c in COMPANIES]
    lines = ["| Company | random base | local only | cohort FedAvg | mixed-domain FedAvg |", "|---|---|---|---|---|"]
    for n in names:
        cells = []
        for k in ("random", "local", "cohort", "mixed"):
            v = np.array([r[k][n] for r in runs])
            cells.append(f"{v.mean():.3f} ± {v.std(ddof=1):.3f}")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    ob = {k: np.array([r["onboarding"][k] for r in runs]) for k in runs[0]["onboarding"]}
    table = "\n".join(lines)
    ob_txt = "\n".join(f"- {k}: AUC {v.mean():.3f} ± {v.std(ddof=1):.3f}" for k, v in ob.items())
    print(table); print(ob_txt)
    Path("docs").mkdir(exist_ok=True)
    Path("docs/PLATFORM_RESULTS.md").write_text(
        f"# Platform experiment results (SYNTHETIC data, {len(seeds)} seeds, {ROUNDS} rounds x {EPOCHS} local epochs)\n\n"
        "Generated by `scripts/run_platform_experiment.py` through the real HTTP server/client boundary.\n"
        "AUC is on each company's own held-out benign + anomaly windows (4 synthetic anomaly types per domain). "
        "Synthetic data: these numbers show the platform mechanics, not real-world accuracy.\n\n"
        f"{table}\n\n## Late-joiner onboarding (new cold-chain company, 100 benign training windows)\n\n{ob_txt}\n",
        encoding="utf-8")
    Path("experiments").mkdir(exist_ok=True)
    Path("experiments/platform_runs.json").write_text(json.dumps(runs, indent=1))


if __name__ == "__main__":
    t = time.time(); main(); print(f"{time.time() - t:.0f}s")
