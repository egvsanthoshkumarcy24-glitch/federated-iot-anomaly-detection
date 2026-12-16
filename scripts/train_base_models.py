"""Train the final base model of each domain with the configuration chosen by scripts/model_search.py,
then evaluate it ONCE on the companies' held-out test sets and simulate federated training.

  python scripts/train_base_models.py                       # all domains
  python scripts/train_base_models.py --domains cold_chain --fed-rounds 10

Model selection uses only platform-owned data (the selection set); company test sets are used only here, for the
final report, and never feed back into any choice.

Writes models/base/<domain>.npz + <domain>.json (model card) and docs/BASE_MODELS.md.

Company evaluation (company-local scaler and score calibration; mean ± std over 3 seeds where training is involved):
  random init      untrained network of the same architecture
  base zero-shot   base model as shipped, no company training             (day 1 for a new company)
  local only       same architecture trained from scratch on the company  (no platform)
  base + 1 round   base model + one round of local training (recommended local settings)
  federated        FedAvg over all companies of the domain, `--fed-rounds` rounds, each with the local settings
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fedplatform import model as M  # noqa: E402
from fedplatform.datasets import Prepared, company_dir, module, platform_dir  # noqa: E402
from fedplatform.registry import DOMAINS  # noqa: E402

OUT = ROOT / "models" / "base"
SEARCH = ROOT / "models" / "search"
LOCAL_EPOCHS = 3
SEEDS = 3
COLS = ["random init", "base zero-shot", "local only", "base + 1 round", "federated"]


def config_for(domain: str) -> tuple[dict, str]:
    f = SEARCH / f"{domain}.json"
    if f.exists():
        return json.loads(f.read_text())["winner"], "models/search (selection-set AUC)"
    m = DOMAINS[domain]["model"]
    return {"hidden": [m["hidden"]], "latent": m["latent"], "noise": 0.0, "lr": 1e-3, "wd": 0.0}, "registry default"


def metrics(w, sc: M.Scaler, p: Prepared) -> dict:
    """What the company itself would measure: local scaler, local calibration, 99th-percentile threshold."""
    cal = M.calibrate(w, sc(p.x_train))
    thr = float(np.percentile(M.anomaly_scores(w, sc(p.x_val), cal), 99))
    s = M.anomaly_scores(w, sc(p.x_test), cal)
    y = p.y_test
    out = {"auc": float(roc_auc_score(y, s)), "pr_auc": float(average_precision_score(y, s)),
           "recall": float((s[y == 1] >= thr).mean()), "fpr": float((s[y == 0] >= thr).mean()),
           "auc_recon_only": float(roc_auc_score(y, M.scores(w, sc(p.x_test))))}
    if p.y_aux is not None and len(p.y_aux) and 0 < p.y_aux.sum() < len(p.y_aux):
        out["aux_auc"] = float(roc_auc_score(p.y_aux, M.anomaly_scores(w, sc(p.x_aux), cal)))
    return out


def agg(rs: list[dict]) -> dict:
    return {k: [float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs]))] for k in rs[0]}


def train_domain(domain: str, fed_rounds: int) -> dict:
    spec = DOMAINS[domain]
    cfg, cfg_src = config_for(domain)
    local = {"epochs": LOCAL_EPOCHS, "lr": cfg["lr"], "noise": cfg["noise"], "weight_decay": cfg["wd"], "mu": 0.0}
    tuned = ROOT / "models" / "federation" / f"tune_{domain}.json"
    if tuned.exists():   # local-round settings chosen by scripts/tune_local.py (platform validation AUC)
        local = {k: json.loads(tuned.read_text())["winner"][k] for k in ("epochs", "lr", "mu", "noise", "weight_decay")}
    base = Prepared.load(platform_dir(domain) / "prepared.npz")
    sc = M.Scaler(base.x_train)
    xtr, xva = sc(base.x_train), sc(base.x_val)
    xsel, ysel = sc(base.x_sel), base.y_sel
    dim = xtr.shape[1]
    sel_auc_of = lambda ww: float(roc_auc_score(ysel, M.anomaly_scores(ww, xsel, M.calibrate(ww, xtr))))  # noqa: E731
    t = time.time()
    cands = []
    for s in range(SEEDS):   # pick the shipped seed by SELECTION-set AUC (platform data only)
        w0 = M.init_weights(dim, cfg["hidden"], cfg["latent"], 2000 + s)
        w, h = M.train_centralized(w0, xtr, xva, max_epochs=100, lr=cfg["lr"], patience=8, seed=s,
                                   noise=cfg["noise"], weight_decay=cfg["wd"], monitor=sel_auc_of)
        cands.append((sel_auc_of(w), s, w, h))
        print(f"[{domain}] seed {s}: selection AUC {cands[-1][0]:.4f}, best epoch {h['best_epoch']}/{len(h['train_loss'])}",
              flush=True)
    sel_auc, seed, w, hist = max(cands, key=lambda c: c[0])
    tr_err, va_err = float(M.scores(w, xtr[:30000]).mean()), float(M.scores(w, xva).mean())
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{domain}.npz", **w)
    card = {"domain": domain, "title": spec["title"], "dataset": spec["dataset"], "dataset_url": spec["dataset_url"],
            "features": list(module(domain).FEATURES), "input_dim": dim,
            "architecture": f"autoencoder {M.describe(w)} (ReLU, linear bottleneck), {M.n_params(w):,} parameters",
            "score": "reconstruction error / median + latent z-distance / median, calibrated locally on the "
                     "company's own normal training rows (model.calibrate / model.anomaly_scores)",
            "config": cfg, "config_source": cfg_src, "recommended_local": local,
            "trained_on": {"entities": spec["base"], "train_rows": int(len(xtr)), "val_rows": int(len(xva)),
                           "selection_rows": int(len(ysel)), "selection_anomalies": int(ysel.sum()),
                           "split": base.meta.get("split"), "selection": base.meta.get("selection")},
            "training": {"optimizer": f"AdamW lr {cfg['lr']}, weight decay {cfg['wd']}, batch 256, "
                                      f"input noise {cfg['noise']}", "early_stopping": "patience 8 on validation loss",
                         "seeds_tried": SEEDS, "seed_chosen": seed,
                         "seed_selection_aucs": [round(c[0], 4) for c in cands],
                         "epochs_run": len(hist["train_loss"]), "best_epoch": hist["best_epoch"],
                         "train_loss_curve": [round(v, 5) for v in hist["train_loss"]],
                         "val_loss_curve": [round(v, 5) for v in hist["val_loss"]],
                         "selection_auc_curve": [round(v, 4) for v in hist["monitor"]],
                         "seconds": round(time.time() - t, 1)},
            "overfitting_check": {"train_error": tr_err, "val_error": va_err,
                                  "val_over_train": va_err / max(tr_err, 1e-12), "selection_auc": sel_auc,
                                  "selection_auc_recon_only": float(roc_auc_score(ysel, M.scores(w, xsel))),
                                  "selection_auc_max_over_epochs": max(hist["monitor"]) if hist["monitor"] else None,
                                  "selection_auc_at_last_epoch": hist["monitor"][-1] if hist["monitor"] else None},
            "usage": "Each company standardises its data with a scaler fitted on its own normal training rows, "
                     "calibrates the score on the same rows (never shared) and alerts above the 99th percentile of "
                     "its own validation scores.",
            "anomaly_definition": spec["anomaly_definition"], "window": spec["window"],
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(f"[{domain}] shipped {M.describe(w)} cfg {cfg}: selection AUC {sel_auc:.4f}, val/train {va_err / tr_err:.2f}",
          flush=True)

    comps = {}
    for cid, c in spec["companies"].items():
        f = company_dir(cid) / "prepared.npz"
        if f.exists():
            p = Prepared.load(f)
            comps[cid] = (c["name"], p, M.Scaler(p.x_train))
    evals = {}
    for cid, (name, p, csc) in comps.items():
        res = {"random init": [], "base zero-shot": [metrics(w, csc, p)], "local only": [], "base + 1 round": []}
        for s in range(SEEDS):
            wr = M.init_weights(dim, cfg["hidden"], cfg["latent"], 3000 + s)
            res["random init"].append(metrics(wr, csc, p))
            wl, _ = M.train_centralized(wr, csc(p.x_train), csc(p.x_val), max_epochs=100, lr=cfg["lr"], patience=8,
                                        seed=s, noise=cfg["noise"], weight_decay=cfg["wd"])
            res["local only"].append(metrics(wl, csc, p))
            wf, _ = M.train_local(w, csc(p.x_train), local["epochs"], lr=local["lr"], mu=local["mu"], seed=s,
                                  noise=local["noise"], weight_decay=local["weight_decay"])
            res["base + 1 round"].append(metrics(wf, csc, p))
        evals[cid] = {"name": name, "test_rows": int(len(p.y_test)), "test_anomalies": int(p.y_test.sum()),
                      "train_rows": int(len(p.x_train)), **{k: agg(v) for k, v in res.items()}}
        print(f"   {cid}: " + "  ".join(f"{k} {evals[cid][k]['auc'][0]:.3f}" for k in res), flush=True)
    # federated simulation: same arithmetic as the host (row-weighted FedAvg, weight cap 30k)
    fed_curve = []
    if comps and fed_rounds:
        g = w
        fed_curve.append({cid: metrics(g, csc, p)["auc"] for cid, (_, p, csc) in comps.items()})
        for r in range(fed_rounds):
            deltas, ns = [], []
            for k, (cid, (_, p, csc)) in enumerate(comps.items()):
                nw, _ = M.train_local(g, csc(p.x_train), local["epochs"], lr=local["lr"], mu=local["mu"],
                                      seed=100 * r + k, noise=local["noise"], weight_decay=local["weight_decay"])
                deltas.append(M.delta(nw, g)); ns.append(min(len(p.x_train), 30000))
            wts = np.array(ns, dtype=float) / sum(ns)
            g = {kk: g[kk] + sum(a * d[kk] for a, d in zip(wts, deltas)) for kk in g}
            fed_curve.append({cid: metrics(g, csc, p)["auc"] for cid, (_, p, csc) in comps.items()})
            print(f"   fed round {r + 1}: mean AUC {np.mean(list(fed_curve[-1].values())):.3f}", flush=True)
        final = {cid: metrics(g, csc, p) for cid, (_, p, csc) in comps.items()}
        for cid in evals:
            evals[cid]["federated"] = {k: [v, 0.0] for k, v in final[cid].items()}
    card["company_evaluation"] = evals
    card["federated_simulation"] = {"rounds": fed_rounds, "local": local, "auc_by_round": fed_curve}
    (OUT / f"{domain}.json").write_text(json.dumps(card, indent=1))
    return card


def write_report(cards: dict) -> None:
    L = ["# Base models (one per domain, pre-trained by the platform)", "",
         "Generated by `scripts/train_base_models.py` with the configuration chosen by `scripts/model_search.py`.",
         "Hyperparameters and the shipped seed were chosen on the platform's own labelled selection set; company "
         "test sets were used only for this report.", "",
         "Anomaly score: reconstruction error + latent-space distance, each divided by its median on the owner's own "
         "normal training rows (calibrated locally, never shared). Threshold: 99th percentile of the owner's own "
         "validation scores.", ""]
    for d, card in cards.items():
        tr, oc, ev = card["training"], card["overfitting_check"], card.get("company_evaluation", {})
        L += [f"## {card['title']} (`{d}`)", "", f"- Dataset: {card['dataset']} — {card['dataset_url']}",
              f"- Model: {card['architecture']}",
              f"- Config ({card['config_source']}): {card['config']}",
              f"- Base data: {card['trained_on']['train_rows']:,} train / {card['trained_on']['val_rows']:,} validation "
              f"rows; selection set {card['trained_on']['selection_rows']:,} rows "
              f"({card['trained_on']['selection_anomalies']:,} anomalous): {card['trained_on'].get('selection')}",
              f"- Training: best epoch {tr['best_epoch']} of {tr['epochs_run']} (early stopping on validation loss); "
              f"seeds' selection AUC {tr['seed_selection_aucs']} → shipped seed {tr['seed_chosen']}",
              f"- Overfitting check: train error {oc['train_error']:.4f}, validation error {oc['val_error']:.4f} "
              f"(ratio {oc['val_over_train']:.2f}); selection AUC {oc['selection_auc']:.4f} "
              f"(reconstruction only {oc['selection_auc_recon_only']:.4f}; best over epochs "
              f"{oc['selection_auc_max_over_epochs']:.4f}, last epoch {oc['selection_auc_at_last_epoch']:.4f})",
              f"- Anomaly label: {card['anomaly_definition']}", ""]
        if ev:
            L += ["Company test AUC (mean ± std over 3 seeds; federated = one simulated run of "
                  f"{card['federated_simulation']['rounds']} FedAvg rounds):", "",
                  "| Company | test rows (anomalous) | " + " | ".join(COLS) + " | recall / FPR (federated) |",
                  "|---|---|" + "---|" * len(COLS) + "---|"]
            for e in ev.values():
                cells = [f"{e[k]['auc'][0]:.3f} ± {e[k]['auc'][1]:.3f}" if k in e else "–" for k in COLS]
                fr = e.get("federated", e["base + 1 round"])
                L.append(f"| {e['name']} | {e['test_rows']:,} ({e['test_anomalies']:,}) | " + " | ".join(cells)
                         + f" | {fr['recall'][0]:.2f} / {fr['fpr'][0]:.3f} |")
            L.append("")
            if any("aux_auc" in e["base zero-shot"] for e in ev.values()):
                L += ["Secondary check on REAL fault labels (service-report windows; noisy, day-resolution), AUC:", "",
                      "| Company | " + " | ".join(COLS) + " |", "|---|" + "---|" * len(COLS)]
                for e in ev.values():
                    L.append(f"| {e['name']} | " + " | ".join(f"{e[k]['aux_auc'][0]:.3f}" if k in e else "–"
                                                             for k in COLS) + " |")
                L.append("")
            fc = card["federated_simulation"]["auc_by_round"]
            if fc:
                L += ["Federated simulation, mean company AUC by round: " +
                      ", ".join(f"r{i} {np.mean(list(r.values())):.3f}" for i, r in enumerate(fc)), ""]
    (ROOT / "docs" / "BASE_MODELS.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="*", default=None)
    ap.add_argument("--fed-rounds", type=int, default=10)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    doms = a.domains or [d for d in DOMAINS if (platform_dir(d) / "prepared.npz").exists()]
    for d in doms:
        train_domain(d, a.fed_rounds)
    cards = {d: json.loads((OUT / f"{d}.json").read_text()) for d in DOMAINS if (OUT / f"{d}.json").exists()}
    write_report({d: c for d, c in cards.items() if "config" in c})


if __name__ == "__main__":
    main()
