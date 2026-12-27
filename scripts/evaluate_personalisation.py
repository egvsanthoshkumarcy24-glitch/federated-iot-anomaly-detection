"""Which part of the model should stay at each company? Compares personalised federated learning with one shared model.

  python scripts/evaluate_personalisation.py --domain healthcare_ecg      # writes models/personalisation/<domain>.json
  python scripts/evaluate_personalisation.py --report                     # writes docs/PERSONALISATION.md

Methods (every one starts from the platform's base model; the shared part passes the validation gate each round):
  shared          one model for everybody (FedAvg + gate), what the platform does without personalisation
  local only      each company trains the base model alone, nothing is shared
  local decoder   the encoder is shared, the decoder stays at the company (FedPer)
  local encoder   the decoder is shared, the encoder stays at the company (LG-FedAvg)
  personal copy   the company also keeps a full personal model, held near the shared one by a proximal term (Ditto)

Two scores per method, averaged over companies and seeds:
  fault test   AUC on the company's held-back NORMAL rows against copies with injected faults. Uses no labels, so a
               company can compute it: this is the only score that may be used to choose a method.
  test AUC     AUC on the company's real labelled test rows. Used here to judge, never to choose.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fedplatform import model as M  # noqa: E402
from fedplatform.autotune import pseudo_anomalies  # noqa: E402
from fedplatform.datasets import Prepared, company_dir  # noqa: E402
from fedplatform.gate import PlatformValidator, decide  # noqa: E402
from fedplatform.registry import DOMAINS  # noqa: E402

OUT = ROOT / "models" / "personalisation"
METHODS = {"shared": {}, "local only": {}, "local decoder": {"keep": "dec."}, "local encoder": {"keep": "enc."},
           "personal copy (mu 0.1)": {"mu": .1}, "personal copy (mu 1)": {"mu": 1.}}


def run_seed(domain: str, seed: int, rounds: int, lr_scale: float) -> list[dict]:
    torch.set_num_threads(1)
    loc = json.loads((ROOT / "models" / "base" / f"{domain}.json").read_text())["recommended_local"]
    lr, prox = loc["lr"] * lr_scale, loc.get("mu", 0.0)
    with np.load(ROOT / "models" / "base" / f"{domain}.npz") as z:
        w0 = {k: z[k].astype(np.float32) for k in z.files}
    C = {}
    for i, cid in enumerate(DOMAINS[domain]["companies"]):
        p = Prepared.load(company_dir(cid) / "prepared.npz")
        sc = M.Scaler(p.x_train)
        held = sc(p.x_val)[:3000]
        C[cid] = {"x": sc(p.x_train), "test": sc(p.x_test), "y": p.y_test, "n": min(len(p.x_train), 30000),
                  "fault": np.vstack([held, pseudo_anomalies(held, 100 + seed)]),
                  "fy": np.r_[np.zeros(len(held)), np.ones(len(held))], "i": i}
    val, tol = PlatformValidator(), 0.005
    base_auc = val(domain, w0)["auc"]

    def judge(w, c):
        cal = M.calibrate(w, c["x"])
        return (float(roc_auc_score(c["fy"], M.anomaly_scores(w, c["fault"], cal))),
                float(roc_auc_score(c["y"], M.anomaly_scores(w, c["test"], cal))))

    def fit(w, c, r, mu=prox, anchor=None):
        return M.train_local(w, c["x"], loc["epochs"], lr=lr, mu=mu, seed=10_000 * seed + 100 * r + c["i"], anchor=anchor,
                             noise=loc["noise"], weight_decay=loc["weight_decay"])[0]

    rows = [{"method": "base model", "seed": seed, "accepted": 0, "company": {cid: judge(w0, c) for cid, c in C.items()}}]
    for name, m in METHODS.items():
        g, best, accepted = w0, base_auc, 0
        keep = m.get("keep")
        own = {cid: w0 for cid in C}                       # the weights a company never sends
        for r in range(1, rounds + 1):
            new = {}
            for cid, c in C.items():
                if name == "local only":
                    own[cid] = fit(own[cid], c, r)
                    continue
                start = {k: (own[cid][k] if keep and k.startswith(keep) else g[k]) for k in g}
                new[cid] = fit(start, c, r)
                if keep:
                    own[cid] = new[cid]
                elif "mu" in m:
                    own[cid] = fit(own[cid], c, r + 50, mu=m["mu"], anchor=g)
            if not new:
                continue
            tot = sum(C[cid]["n"] for cid in new)
            cand = {k: g[k] if keep and k.startswith(keep) else g[k] + sum(C[cid]["n"] / tot * (new[cid][k] - g[k]) for cid in new)
                    for k in g}
            v = val(domain, cand)
            if decide(v, best, tol, True)[0]:
                g, best, accepted = cand, max(best, v["auc"]), accepted + 1

        def model_of(cid):
            if name == "shared":
                return g
            return {k: own[cid][k] if k.startswith(keep) else g[k] for k in g} if keep else own[cid]
        rows.append({"method": name, "seed": seed, "accepted": accepted,
                     "company": {cid: judge(model_of(cid), c) for cid, c in C.items()}})
        print(f"[{domain}] seed {seed} lr x{lr_scale:g} {name:24s} fault {np.mean([a for a, _ in rows[-1]['company'].values()]):.3f} "
              f"test {np.mean([b for _, b in rows[-1]['company'].values()]):.3f} published {accepted}/{rounds}", flush=True)
    return [{**r, "lr_scale": lr_scale} for r in rows]


def table(rows: list[dict]) -> list[dict]:
    out = []
    for key in dict.fromkeys((r["lr_scale"], r["method"]) for r in rows):
        rs = [r for r in rows if (r["lr_scale"], r["method"]) == key]
        a = np.array([[v for v in r["company"].values()] for r in rs])            # seed x company x (fault, test)
        out.append({"lr_scale": key[0], "method": key[1], "fault": a[..., 0].mean(), "test": a[..., 1].mean(),
                    "test_sd": a[..., 1].mean(1).std(ddof=1) if len(rs) > 1 else 0.0, "accepted": np.mean([r["accepted"] for r in rs]),
                    "company": dict(zip(rs[0]["company"], a[..., 1].mean(0)))})
    return out


def report() -> None:
    L = ["# Personalised models", "",
         "Generated by `scripts/evaluate_personalisation.py --report`. Question: should every company use exactly the same "
         "model, or keep some layers for itself? All methods start from the base model, and the shared part has to pass the "
         "host's validation gate every round. *Fault test* needs no labels and is the only score that may choose a method. "
         "*Test AUC* uses the companies' real labels and only judges the result. *Published* counts the rounds the gate let "
         "through.", ""]
    for f in sorted(OUT.glob("*.json")):
        r = json.loads(f.read_text())
        T = table(r["rows"])
        ids = list(T[0]["company"])
        L += [f"## {DOMAINS[r['domain']]['title']}", "", f"{r['rounds']} rounds, mean of {r['seeds']} seeds. The seeds change "
              "training order and noise, not the data, so the spread between seeds says nothing about other companies.", "",
              "| learning rate | method | fault test | test AUC | " + " | ".join(ids) + " | published |", "|---" * (5 + len(ids)) + "|"]
        for t in T:
            if t["method"] == "base model" and t["lr_scale"] != T[0]["lr_scale"]:
                continue
            L.append(f"| x{t['lr_scale']:g} | {t['method']} | {t['fault']:.3f} | {t['test']:.3f} | "
                     + " | ".join(f"{v:.3f}" for v in t["company"].values())
                     + f" | {'' if t['method'] in ('base model', 'local only') else format(t['accepted'], '.0f') + '/' + str(r['rounds'])} |")
        L.append("")
    L += ["## What we took from it", "",
          "- **ECG uses a local decoder** with ten times the learning rate. Mean test AUC rises from 0.792 to 0.812, and the "
          "shared encoder passes the gate every round, where the fully shared model never did.",
          "- The label-free fault test puts training alone first and the local decoder a close second, the same order as the "
          "real labels. We took the local decoder because it is the best method that still shares something.",
          "- The gain is not even: St. Mary's and CityHeart improve, Riverside gets slightly worse (0.930 to 0.919).",
          "- **On ECG, training alone is still a little better than sharing** (0.817). Personalisation makes the federation "
          "useful to take part in; it does not show that sharing the encoder helps these three hospitals. More hospitals, or "
          "hospitals with little data, are needed to test that.",
          "- Pumps and IoT gain nothing worth having, so there the whole model stays shared.",
          "- ECG was the domain with the known problem and its test labels had been looked at before, so treat the gain as a "
          "result to confirm on new hospitals.", ""]
    (ROOT / "docs" / "PERSONALISATION.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", choices=list(DOMAINS))
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--lr-scales", type=float, nargs="+", default=[1, 10])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report()
    if a.domain:
        with ProcessPoolExecutor(a.workers) as ex:
            jobs = [ex.submit(run_seed, a.domain, s, a.rounds, l) for l in a.lr_scales for s in range(a.seeds)]
            rows = [r for j in jobs for r in j.result()]
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{a.domain}.json").write_text(json.dumps({"domain": a.domain, "rounds": a.rounds, "seeds": a.seeds, "rows": rows}, indent=1))
        for t in table(rows):
            print(f"x{t['lr_scale']:<4g}{t['method']:24s} fault {t['fault']:.3f}  test {t['test']:.3f} ±{t['test_sd']:.3f}  "
                  + " ".join(f"{c} {v:.3f}" for c, v in t["company"].items()))


if __name__ == "__main__":
    main()
