"""What can one malicious company do to the shared model, and how much of it does the host stop?

  python scripts/attack_test.py --domain industrial_pumps       # writes models/attacks/<domain>.json
  python scripts/attack_test.py --report                        # writes docs/ATTACKS.md

Runs the real host application (login, upload checks, norm clip, merge, validation gate) in-process. One company of the
domain attacks in every round, the others train honestly. Every company takes the attacker's place once.

Attacks:
  none            everybody is honest (also measures how often the defences hurt honest companies)
  sign flip       sends the opposite of its honest update, ten times larger
  random noise    sends noise as large as the host's clipping limit allows
  hide faults     trains on its own FAULTY rows so that the model learns to treat faults as normal, then boosts the update
  quiet poison    the same, but scaled to the size of an honest update so it does not stand out
  + false rows    any of these with a claimed row count of 30,000, which the host cannot check

Defences: no gate; gate; gate + retry (after a rejection the host retries without one company at a time); and that plus a
size limit (an update larger than 3 times the round's median is shrunk to that size). The last one is the default.
Reported: detection quality on the HONEST companies' own test sets after the last round, and rounds published.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fedplatform import model as M  # noqa: E402
from fedplatform.client import HostClient, recommended_local, update_of  # noqa: E402
from fedplatform.datasets import Prepared, company_dir  # noqa: E402
from fedplatform.registry import DOMAINS  # noqa: E402

OUT = ROOT / "models" / "attacks"
DEFENCES = {"no gate": {"gate": False, "size_limit": 0}, "gate": {"gate": True, "gate_recover": False, "size_limit": 0},
            "gate + retry": {"gate": True, "gate_recover": True, "size_limit": 0},
            "gate + retry + size limit": {"gate": True, "gate_recover": True, "size_limit": 3.0}}
ATTACKS = ["none", "sign flip", "random noise", "hide faults", "quiet poison", "sign flip + false rows", "quiet poison + false rows"]


def bad_update(kind: str, honest: M.Weights, start: M.Weights, g: dict, faulty: np.ndarray, seed: int, limit: float) -> M.Weights:
    size = M.norm(honest)
    if kind == "sign flip":
        return {k: -10 * v for k, v in honest.items()}
    if kind == "random noise":
        r = np.random.default_rng(seed)
        d = {k: r.normal(size=v.shape).astype(np.float32) for k, v in honest.items()}
        return {k: v * (limit / M.norm(d)) for k, v in d.items()}
    new, _ = M.train_local(start, faulty, 30, lr=1e-3, seed=seed)
    d = update_of(new, g)
    scale = size / M.norm(d) if kind == "quiet poison" else 10.0
    return {k: v * scale for k, v in d.items()}


def run(domain: str, attacker: str, attack: str, defence: str, rounds: int, seed: int, max_rows: int = 0) -> dict:
    import torch
    from fastapi.testclient import TestClient

    from fedplatform.server import create_app
    torch.set_num_threads(1)
    logging.disable(logging.INFO)
    ids = list(DOMAINS[domain]["companies"])
    kind = attack.removesuffix(" + false rows")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        web = TestClient(create_app(tmp, admin_password="pw", cfg_override={domain: {"min_clients": len(ids), **DEFENCES[defence]}}))
        adm = {"Authorization": "Bearer " + web.post("/api/admin/login", json={"password": "pw"}).json()["token"]}
        C = {}
        for i, cid in enumerate(ids):
            pw = web.post("/api/admin/companies", headers=adm, json={"name": cid, "domain": domain, "company_id": cid}).json()["password"]
            hc = HostClient("http://host", http=web)
            hc.login(cid, pw)
            p = Prepared.load(company_dir(cid) / "prepared.npz")
            if max_rows:             # random subset, the same one in every run
                r = np.random.default_rng(i)
                a, b = (np.sort(r.permutation(len(x))[:max_rows]) for x in (p.x_train, p.x_test))
                p.x_train, p.x_test, p.y_test = p.x_train[a], p.x_test[b], p.y_test[b]
            sc = M.Scaler(p.x_train)
            C[cid] = {"hc": hc, "x": sc(p.x_train), "test": sc(p.x_test), "y": p.y_test, "own": None, "i": i}

        def held(c, g):          # the model a company uses: shared layers + its private ones, if the domain has any
            private = (g["personal"] or {}).get("layers")
            return {k: c["own"][k] if private and c["own"] and k.startswith(private) else v for k, v in g["weights"].items()}
        for r in range(rounds):
            for cid, c in C.items():
                g = c["hc"].model()
                rec, start = recommended_local(g["card"], g["personal"]), held(c, g)
                new, _ = M.train_local(start, c["x"], rec["epochs"], lr=rec["lr"], mu=rec["mu"], seed=1000 * seed + 10 * r + c["i"],
                                       noise=rec["noise"], weight_decay=rec["weight_decay"])
                d, n = update_of(new, g), len(c["x"])
                if cid == attacker and attack != "none":
                    d = bad_update(kind, d, start, g, c["test"][c["y"] == 1], seed + r, 25.0)
                    n = 30000 if attack.endswith("false rows") else n
                c["hc"].upload(g["round"], n, d)
                c["own"] = new
        dom = web.get(f"/api/admin/domains/{domain}", headers=adm).json()
        auc = {}
        for cid, c in C.items():
            from sklearn.metrics import roc_auc_score
            w = held(c, c["hc"].model())
            auc[cid] = float(roc_auc_score(c["y"], M.anomaly_scores(w, c["test"], M.calibrate(w, c["x"]))))
        H = dom["history"]
        return {"attack": attack, "defence": defence, "attacker": attacker, "seed": seed, "auc": auc,
                "validation": H[-1]["published_validation_auc"], "accepted": sum(h["gate"]["accepted"] for h in H),
                "left_out": [h["gate"]["excluded"] for h in H]}


def summary(rows: list[dict]) -> list[dict]:
    out = []
    for a in ATTACKS:
        for df in DEFENCES:
            rs = [r for r in rows if (r["attack"], r["defence"]) == (a, df)]
            left = [x for r in rs for x in r["left_out"] if x]
            out.append({"attack": a, "defence": df, "rounds": len(rs[0]["left_out"]),
                        "honest": np.mean([np.mean([v for c, v in r["auc"].items() if c != r["attacker"]]) for r in rs]),
                        "worst": min(np.mean([v for c, v in r["auc"].items() if c != r["attacker"]]) for r in rs),
                        "validation": np.mean([r["validation"] for r in rs]), "published": np.mean([r["accepted"] for r in rs]),
                        "right": sum(x == r["attacker"] for r in rs for x in r["left_out"] if x) if a != "none" else 0,
                        "left": len(left), "total": sum(len(r["left_out"]) for r in rs)})
    return out


def report() -> None:
    L = ["# Attack test", "", "Generated by `scripts/attack_test.py --report`. The real host application runs with three companies, "
         "one of which attacks in every round. Each company takes the attacker's place once, so every line is the mean of three "
         "runs. *Honest AUC* is measured on the other companies' own test sets, which no defence ever sees.", "",
         "| attack | what the company sends |", "|---|---|",
         "| sign flip | the opposite of its honest update, ten times larger |",
         "| random noise | noise as large as the host's clipping limit allows |",
         "| hide faults | an update trained on its faulty rows, so faults look normal, ten times larger |",
         "| quiet poison | the same, scaled to the size of an honest update |",
         "| + false rows | also claims 30,000 training rows, which the host cannot check |", ""]
    for f in sorted(OUT.glob("*.json")):
        r = json.loads(f.read_text())
        S = {(s["attack"], s["defence"]): s for s in summary(r["rows"])}
        L += [f"## {DOMAINS[r['domain']]['title']}", "", f"{r['rounds']} rounds, seed {r['seed']}{f", at most {r['max_rows']:,} training and test rows per company" if r.get('max_rows') else ''}. Each cell: honest AUC, rounds published.", "",
              "| attack | " + " | ".join(DEFENCES) + " |", "|---" * (1 + len(DEFENCES)) + "|"]
        for a in ATTACKS:
            L.append(f"| {a} | " + " | ".join(f"{S[a, d]['honest']:.3f}, {S[a, d]['published']:.1f}/{r['rounds']}" for d in DEFENCES) + " |")
        L += ["", f"Companies left out by the retry (attacker / anybody), out of {3 * r['rounds']} rounds: " + "; ".join(
            f"{a} {S[a, 'gate + retry + size limit']['right']}/{S[a, 'gate + retry + size limit']['left']}" for a in ATTACKS) + " (all defences).", ""]
    L += ["## What it shows", "",
          "- **Without the gate one company can do real damage**: honest AUC falls from 0.92 to 0.59 on cold chain, from 0.81 to 0.72 on "
          "ECG and from 0.91 to 0.83 on pumps. IoT attacks are so easy to detect that it only drops from 0.999 to 0.980.",
          "- **The gate alone protects quality but can be used to block progress.** One attacker made it reject every round on "
          "cold chain, ECG and IoT. Retrying without one company at a time gets nearly all rounds published again.",
          "- **The gate can be fooled.** On pumps, large random noise *raised* the score on the platform's validation data to 0.92 "
          "while honest companies fell to 0.88. A score on one validation set is not proof of a good model. The size limit "
          "closes this case.",
          "- **Without an attack the defences cost nothing here**: no honest company was left out and no update was shrunk enough "
          "to change the result.",
          "- **With all defences, honest AUC stays within 0.006 of the run without an attack** in every case tested.",
          "- **Leaving a company out is not a verdict.** With quiet poisoning on ECG, an honest company was left out in one of "
          "the three cases.",
          "- **Quiet poisoning gets through**, and does little harm in three to five rounds (about 0.005 at most). A longer campaign was not tested.",
          "- **Row counts are taken on trust.** Claiming 30,000 rows makes a small company dominate the average.",
          "", "Not tested: several attackers working together, an attacker who knows the platform's validation data, hidden "
          "triggers (backdoors), and more than one seed. Cold chain and IoT were run "
          "shorter and on a random part of the rows to save time. The retry cannot help against two bad updates in the same round.", ""]
    (ROOT / "docs" / "ATTACKS.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", choices=list(DOMAINS))
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=0, help="use at most this many training and test rows per company (0 = all)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report()
    if a.domain:
        with ProcessPoolExecutor(a.workers) as ex:
            jobs = [ex.submit(run, a.domain, who, k, df, a.rounds, a.seed, a.max_rows)
                    for k in ATTACKS for df in DEFENCES for who in DOMAINS[a.domain]["companies"]]
            rows = [j.result() for j in jobs]
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{a.domain}.json").write_text(json.dumps({"domain": a.domain, "rounds": a.rounds, "seed": a.seed, "max_rows": a.max_rows, "rows": rows}, indent=1))
        for s in summary(rows):
            print(f"{s['attack']:27s}{s['defence']:26s} honest AUC {s['honest']:.3f} worst {s['worst']:.3f} val {s['validation']:.3f} "
                  f"published {s['published']:.1f}/{s['rounds']} left out {s['left']} ({s['right']} right) of {s['total']}")


if __name__ == "__main__":
    main()
