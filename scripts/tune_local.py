"""Tune the LOCAL-training settings companies use in each federated round.

  python scripts/tune_local.py --domain cold_chain --rounds 5

Each candidate setting (local epochs x learning rate x FedProx mu) is run as `rounds` rounds of FedAvg over the
companies' TRAINING rows, starting from the base model, without the gate. Settings are ranked by the platform
validation AUC after the last round (the same check the host's gate uses; platform data only). This is federated
hyperparameter tuning: in production each candidate would be a short federated run on the companies' machines.
Company TEST sets are reported for information and never used to choose.

Writes models/federation/tune_<domain>.json; --apply writes the winner into models/base/<domain>.json as
"recommended_local" (the setting the portal and the client use).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fedplatform import model as M  # noqa: E402
from fedplatform.datasets import Prepared, company_dir  # noqa: E402
from fedplatform.gate import PlatformValidator  # noqa: E402
from fedplatform.registry import DOMAINS  # noqa: E402

OUT = ROOT / "models" / "federation"
EPOCHS = [1, 3]
LR_MULT = [1.0, 0.3, 0.1]
MUS = [0.0, 1.0]


def company_auc(w, p: Prepared, sc: M.Scaler) -> float:
    cal = M.calibrate(w, sc(p.x_train))
    return float(roc_auc_score(p.y_test, M.anomaly_scores(w, sc(p.x_test), cal)))


def simulate(w0, comps, val, domain, s: dict, rounds: int) -> list[dict]:
    g, out = w0, []
    for r in range(1, rounds + 1):
        deltas, ns = [], []
        for k, (p, sc) in enumerate(comps.values()):
            nw, _ = M.train_local(g, sc(p.x_train), s["epochs"], lr=s["lr"], mu=s["mu"], seed=1000 * r + k,
                                  noise=s["noise"], weight_decay=s["weight_decay"])
            deltas.append(M.delta(nw, g)); ns.append(min(len(p.x_train), 30000))
        wts = np.array(ns, dtype=float) / sum(ns)
        g = {kk: g[kk] + sum(a * d[kk] for a, d in zip(wts, deltas)) for kk in g}
        out.append({"round": r, "validation_auc": val(domain, g)["auc"],
                    "company_auc": {cid: company_auc(g, p, sc) for cid, (p, sc) in comps.items()}})
    return out


def tune(domain: str, rounds: int) -> dict:
    card = json.loads((ROOT / "models" / "base" / f"{domain}.json").read_text())
    base_lr = card["config"]["lr"]
    noise, wd = card["config"]["noise"], card["config"]["wd"]
    with np.load(ROOT / "models" / "base" / f"{domain}.npz") as z:
        w0 = {k: z[k].astype(np.float32) for k in z.files}
    comps = {}
    for cid in DOMAINS[domain]["companies"]:
        p = Prepared.load(company_dir(cid) / "prepared.npz")
        comps[cid] = (p, M.Scaler(p.x_train))
    val = PlatformValidator()
    v0 = val(domain, w0)["auc"]
    c0 = {cid: company_auc(w0, p, sc) for cid, (p, sc) in comps.items()}
    print(f"[{domain}] base: validation {v0:.4f}, mean company test {np.mean(list(c0.values())):.4f}", flush=True)
    runs = []
    for ep, lm, mu in itertools.product(EPOCHS, LR_MULT, MUS):
        s = {"epochs": ep, "lr": base_lr * lm, "mu": mu, "noise": noise, "weight_decay": wd}
        t = time.time()
        log = simulate(w0, comps, val, domain, s, rounds)
        runs.append({"setting": s, "final_validation_auc": log[-1]["validation_auc"],
                     "min_validation_auc": min(x["validation_auc"] for x in log), "rounds": log})
        print(f"[{domain}] epochs {ep} lr {s['lr']:.1e} mu {mu}: validation by round "
              + " ".join(f"{x['validation_auc']:.4f}" for x in log)
              + f" | company test (info) {np.mean(list(log[-1]['company_auc'].values())):.4f}  {time.time() - t:.0f}s",
              flush=True)
    # winner: best final validation AUC; ties (within 0.001) -> the cheaper / gentler setting listed first
    best = max(r["final_validation_auc"] for r in runs)
    win = next(r for r in runs if r["final_validation_auc"] >= best - 0.001)
    res = {"domain": domain, "rounds": rounds, "base_validation_auc": v0, "base_company_auc": c0,
           "winner": win["setting"], "winner_final_validation_auc": win["final_validation_auc"],
           "improves_on_base": win["final_validation_auc"] > v0, "runs": runs}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"tune_{domain}.json").write_text(json.dumps(res, indent=1))
    print(f"[{domain}] WINNER {win['setting']}: validation {win['final_validation_auc']:.4f} (base {v0:.4f})", flush=True)
    return res


def apply(domain: str) -> None:
    res = json.loads((OUT / f"tune_{domain}.json").read_text())
    f = ROOT / "models" / "base" / f"{domain}.json"
    card = json.loads(f.read_text())
    w = res["winner"]
    card["recommended_local"] = {"epochs": w["epochs"], "lr": w["lr"], "mu": w["mu"], "noise": w["noise"],
                                 "weight_decay": w["weight_decay"]}
    card["recommended_local_source"] = (f"scripts/tune_local.py: {res['rounds']} simulated FedAvg rounds per setting, "
                                        f"ranked by platform validation AUC "
                                        f"({res['winner_final_validation_auc']:.4f} vs base {res['base_validation_auc']:.4f})")
    f.write_text(json.dumps(card, indent=1))
    print(f"[{domain}] recommended_local <- {card['recommended_local']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--apply", action="store_true", help="only write the stored winner into the model card")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.apply:
        apply(a.domain)
    else:
        tune(a.domain, a.rounds)


if __name__ == "__main__":
    main()
