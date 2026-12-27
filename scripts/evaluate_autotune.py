"""Does the automatic choice of training settings (fedplatform/autotune.py) hold up on real test labels?

  python scripts/evaluate_autotune.py --domains industrial_pumps healthcare_ecg

For every company: let autotune pick a setting WITHOUT labels, then train the base model one local round with every
candidate and measure test AUC. Labels are used only here, to judge the choice; never feed these numbers back into it.
Columns: received = base model, default = platform's recommended setting, picked = autotune's choice, best = oracle.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fedplatform import autotune  # noqa: E402
from fedplatform.client import Workspace, recommended_local  # noqa: E402
from fedplatform.datasets import company_dir  # noqa: E402
from fedplatform.registry import DOMAINS  # noqa: E402
from scripts.run_demo import find_companies  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domains", nargs="+", choices=list(DOMAINS), default=list(DOMAINS), metavar="DOMAIN")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(f"{'company':18s} received default  picked    best   chosen setting")
    for cid, d in find_companies(a.domains)[0]:
        with np.load(ROOT / "models" / "base" / f"{d}.npz") as z:
            w = {k: z[k].astype(np.float32) for k in z.files}
        ws = Workspace(company_dir(cid))
        ws.prepare()
        rec = recommended_local(json.loads((ROOT / "models" / "base" / f"{d}.json").read_text()))
        rec.update({k: v for k, v in (ws.info.get("train_defaults") or {}).items() if k in ("epochs", "lr", "mu")})
        t = autotune.choose(w, ws.scaler(ws.data.x_train), rec, seed=a.seed)
        auc = {}
        for c in t["tried"]:
            new, _ = ws.train(w, c["epochs"], c["lr"], c["mu"], seed=a.seed, noise=rec["noise"], weight_decay=rec["weight_decay"])
            auc[(c["epochs"], c["lr"], c["mu"])] = ws.evaluate(new)["auc"]
        key = (t["epochs"], t["lr"], t["mu"])
        if not auc:
            print(f"{cid:18s} too little data")
            continue
        print(f"{cid:18s}   {ws.evaluate(w)['auc']:.3f}   {next(iter(auc.values())):.3f}   {auc[key]:.3f}   {max(auc.values()):.3f}   "
              f"{key[0]} epochs, lr {key[1]:g}, mu {key[2]:g} ({t['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
