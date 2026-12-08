"""Hyperparameter search for each domain's base model, using ONLY platform-owned data.

  python scripts/model_search.py --domain healthcare_ecg        -> models/search/healthcare_ecg.json

Selection metric: ROC-AUC on the platform's labelled SELECTION set (platform-owned entities: held-out patients /
devices / runs / freezer hours). Company data is never read here, so choosing hyperparameters cannot leak
company test data into the model.

  stage 1  architecture x denoising noise          (lr 1e-3, no weight decay, 1 seed)
  stage 2  top-3 architectures x lr x weight decay (1 seed)
  stage 3  top-3 configs x 3 seeds                 -> winner = best mean selection AUC
Reference baselines on the same split: untrained network, PCA reconstruction error, Isolation Forest.
Overfitting diagnostics per run: train vs validation loss, best epoch, selection AUC per epoch (final configs).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fedplatform import model as M  # noqa: E402
from fedplatform.datasets import Prepared, cap_rows, platform_dir  # noqa: E402

ARCHS = [([32], 8), ([64], 8), ([64], 16), ([128], 16), ([128, 32], 8), ([128, 64], 16)]
NOISES = [0.0, 0.1]
LRS = [1e-3, 3e-4]
WDS = [0.0, 1e-4]
SEARCH_ROWS = 60_000
OUT = ROOT / "models" / "search"


def run(cfg, xtr, xva, xsel, ysel, seed, max_epochs, monitor=False):
    dim = xtr.shape[1]
    w0 = M.init_weights(dim, cfg["hidden"], cfg["latent"], 1000 + seed)
    mon = (lambda w: roc_auc_score(ysel, M.anomaly_scores(w, xsel, M.calibrate(w, xtr)))) if monitor else None
    t = time.time()
    w, h = M.train_centralized(w0, xtr, xva, max_epochs=max_epochs, lr=cfg["lr"], patience=6, seed=seed,
                               noise=cfg["noise"], weight_decay=cfg["wd"], monitor=mon)
    s = M.anomaly_scores(w, xsel, M.calibrate(w, xtr))
    s_rec = M.scores(w, xsel)
    tr_err = float(M.scores(w, xtr[:20000]).mean())
    va_err = float(M.scores(w, xva).mean())
    return w, {**cfg, "seed": seed, "sel_auc": float(roc_auc_score(ysel, s)),
               "sel_auc_recon_only": float(roc_auc_score(ysel, s_rec)),
               "sel_pr_auc": float(average_precision_score(ysel, s)), "train_err": tr_err, "val_err": va_err,
               "val_over_train": va_err / max(tr_err, 1e-12), "best_epoch": h["best_epoch"],
               "epochs_run": len(h["train_loss"]), "params": M.n_params(w), "seconds": round(time.time() - t, 1),
               "train_curve": [round(v, 5) for v in h["train_loss"]], "val_curve": [round(v, 5) for v in h["val_loss"]],
               "sel_auc_curve": [round(v, 4) for v in h["monitor"]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=60)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    p = Prepared.load(platform_dir(a.domain) / "prepared.npz")
    sc = M.Scaler(p.x_train)
    xtr = sc(cap_rows(p.x_train, SEARCH_ROWS, 0))
    xva, xsel, ysel = sc(p.x_val), sc(p.x_sel), p.y_sel
    log = lambda m: print(f"[{a.domain}] {m}", flush=True)  # noqa: E731
    log(f"train {len(xtr)}, val {len(xva)}, selection {len(ysel)} ({int(ysel.sum())} anomalous), dim {xtr.shape[1]}")

    # reference baselines
    base = {}
    pca = PCA(n_components=0.95, random_state=0).fit(xtr)
    rec = pca.inverse_transform(pca.transform(xsel))
    base["pca_95var"] = {"sel_auc": float(roc_auc_score(ysel, ((rec - xsel) ** 2).mean(1))),
                         "components": int(pca.n_components_)}
    iso = IsolationForest(n_estimators=200, random_state=0, n_jobs=a.threads).fit(xtr)
    base["isolation_forest"] = {"sel_auc": float(roc_auc_score(ysel, -iso.score_samples(xsel)))}
    base["distance_from_mean"] = {"sel_auc": float(roc_auc_score(ysel, (xsel ** 2).mean(1)))}
    log("baselines " + ", ".join(f"{k} {v['sel_auc']:.4f}" for k, v in base.items()))

    results = []
    for hidden, latent in ARCHS:                                   # stage 1
        for noise in NOISES:
            cfg = {"hidden": hidden, "latent": latent, "noise": noise, "lr": 1e-3, "wd": 0.0}
            _, r = run(cfg, xtr, xva, xsel, ysel, 0, a.max_epochs)
            r["stage"] = 1
            results.append(r)
            log(f"s1 {hidden}-{latent} noise {noise}: sel AUC {r['sel_auc']:.4f}  val/train {r['val_over_train']:.2f}  "
                f"best ep {r['best_epoch']}/{r['epochs_run']}  {r['seconds']}s")
    top = sorted(results, key=lambda r: -r["sel_auc"])[:3]
    for t in top:                                                  # stage 2
        for lr in LRS:
            for wd in WDS:
                if lr == 1e-3 and wd == 0.0:
                    continue
                cfg = {"hidden": t["hidden"], "latent": t["latent"], "noise": t["noise"], "lr": lr, "wd": wd}
                _, r = run(cfg, xtr, xva, xsel, ysel, 0, a.max_epochs)
                r["stage"] = 2
                results.append(r)
                log(f"s2 {cfg}: sel AUC {r['sel_auc']:.4f}  val/train {r['val_over_train']:.2f}")
    key = lambda r: json.dumps({k: r[k] for k in ("hidden", "latent", "noise", "lr", "wd")})  # noqa: E731
    seen, finalists = set(), []
    for r in sorted(results, key=lambda r: -r["sel_auc"]):
        if key(r) not in seen:
            seen.add(key(r)); finalists.append(r)
        if len(finalists) == 3:
            break
    stage3 = []
    for f in finalists:                                            # stage 3
        cfg = {k: f[k] for k in ("hidden", "latent", "noise", "lr", "wd")}
        runs = [run(cfg, xtr, xva, xsel, ysel, s, a.max_epochs, monitor=True)[1] for s in range(3)]
        aucs = [r["sel_auc"] for r in runs]
        stage3.append({"config": cfg, "sel_auc_mean": float(np.mean(aucs)), "sel_auc_std": float(np.std(aucs)),
                       "val_over_train_mean": float(np.mean([r["val_over_train"] for r in runs])),
                       "best_epoch_mean": float(np.mean([r["best_epoch"] for r in runs])), "runs": runs})
        log(f"s3 {cfg}: sel AUC {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
    winner = max(stage3, key=lambda r: r["sel_auc_mean"])
    rand = M.init_weights(xtr.shape[1], winner["config"]["hidden"], winner["config"]["latent"], 1000)
    base["untrained_network"] = {"sel_auc": float(roc_auc_score(ysel, M.anomaly_scores(rand, xsel, M.calibrate(rand, xtr)))),
                                 "sel_auc_recon_only": float(roc_auc_score(ysel, M.scores(rand, xsel)))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.domain}.json").write_text(json.dumps(
        {"domain": a.domain, "winner": winner["config"], "winner_sel_auc": [winner["sel_auc_mean"], winner["sel_auc_std"]],
         "baselines": base, "stage3": stage3, "all_runs": results,
         "data": {"train": len(xtr), "val": len(xva), "selection": int(len(ysel)), "selection_anomalies": int(ysel.sum())},
         "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    log(f"WINNER {winner['config']} sel AUC {winner['sel_auc_mean']:.4f} ± {winner['sel_auc_std']:.4f}; "
        f"untrained {base['untrained_network']['sel_auc']:.4f}")


if __name__ == "__main__":
    main()
