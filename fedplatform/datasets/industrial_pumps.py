"""Industrial pumps: SKAB (Skoltech Anomaly Benchmark) water-circulation testbed, real 1 Hz sensor data.

Entity = one experiment run (CSV file). Splits are made BY FILE: a run is entirely train, val or test, so
overlapping training windows can never share rows with test windows (rule 3).
Caveat: all runs come from ONE physical testbed; the 'companies' are partitions of runs, not different plants.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import Prepared, stat_names, summarise

BASE_URL = "https://raw.githubusercontent.com/waico/SKAB/master/data/"
CHANNELS = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure", "Temperature",
            "Thermocouple", "Voltage", "Volume Flow RateRMS"]
FEATURES = stat_names([c.replace(" ", "_") for c in CHANNELS])
WIN, TRAIN_STRIDE, CALIB = 20, 5, 60   # 20 s windows; training windows overlap (stride 5), test windows do not
TRAIN_FRAC, VAL_FRAC = 0.5, 0.125
SHARED_FILES: list[str] = []


def _fname(entity: str) -> str:
    return entity.replace("/", "__") + ".csv"


def download(raw: Path, entities: list[str]) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for e in entities:
        out = raw / _fname(e)
        if not out.exists():
            req = urllib.request.Request(BASE_URL + e + ".csv", headers={"User-Agent": "fedplatform-dataset-downloader"})
            out.write_bytes(urllib.request.urlopen(req, timeout=60).read())


def entity_files(raw: Path, entity: str) -> list[Path]:
    return [raw / _fname(entity)]


def load_run(raw: Path, entity: str) -> tuple[np.ndarray, np.ndarray]:
    """Sensor matrix and labels of one run, CALIBRATED: minus the mean of the run's first CALIB seconds.

    Runs start in different operating regimes (flow 32 / 76 / 125 L/min) and temperatures drift ~10 C across
    runs, so absolute levels say more about the regime than about faults. Subtracting a warm-up baseline (what a
    plant would record at pump start) removes that. Every SKAB fault starts after >= 104 s, so the warm-up is normal.
    """
    df = pd.read_csv(raw / _fname(entity), sep=";", parse_dates=["datetime"]).sort_values("datetime")
    y = df["anomaly"].to_numpy(dtype=np.int64) if "anomaly" in df else np.zeros(len(df), dtype=np.int64)
    v = df[CHANNELS].to_numpy(dtype=np.float64)
    return v - v[:CALIB].mean(0), y


def windows(v: np.ndarray, y: np.ndarray, stride: int, start: int = 0, stop: int | None = None):
    stop = len(v) if stop is None else stop
    starts = np.arange(start, stop - WIN + 1, stride)
    if len(starts) == 0:
        return np.zeros((0, len(FEATURES)), np.float32), np.zeros(0, np.int64), np.zeros(0, np.int64)
    w = np.stack([v[s:s + WIN] for s in starts])
    lab = np.array([y[s:s + WIN] for s in starts])
    return summarise(w).astype(np.float32), (lab.mean(1) > 0.5).astype(np.int64), lab.max(1)


def _order(e: str) -> tuple[str, int]:
    group, _, num = e.rpartition("/")
    return (group, int(num) if num.isdigit() else 0)


def featurize(owner_raw: Path, entities: list[str], role: str, test_entities: list[str] | None = None) -> Prepared:
    if role == "base":   # platform runs, one per operating regime; per run: first 85% train, last 15% val
        xt, xv, et, xs, ys = [], [], [], [], []
        for e in entities:
            v, y = load_run(owner_raw, e)
            stop = int(np.argmax(y)) if y.any() else len(v)   # only the normal stretch before any fault
            cut = int(stop * 0.85)
            x, _, a = windows(v, y, TRAIN_STRIDE, 0, cut)
            xt.append(x[a == 0]); et += [e] * int((a == 0).sum())
            x, _, a = windows(v, y, WIN, cut, stop)
            xv.append(x[a == 0])
            x, lab, a = windows(v, y, WIN, cut)               # selection: everything after the training stretch
            keep = (lab == 1) | (a == 0)
            xs.append(x[keep]); ys.append(lab[keep])
        p = Prepared(np.concatenate(xt), np.concatenate(xv), ent_train=np.array(et),
                     meta={"split": "per run: first 85% of the pre-fault normal stretch train, rest val (by time)",
                           "entities": entities, "selection": "platform runs after their training stretch, incl. faults"})
        p.x_sel, p.y_sel = np.concatenate(xs), np.concatenate(ys)
        p.cat_sel = np.where(p.y_sel == 1, "fault", "normal")
        return p
    tr_runs, va_runs, te_runs = [], [], []
    for group in sorted({_order(e)[0] for e in entities}):   # split each experiment group in recorded order
        runs = sorted([e for e in entities if _order(e)[0] == group], key=_order)
        n_tr = max(1, int(round(len(runs) * TRAIN_FRAC)))
        n_va = max(1, int(round(len(runs) * VAL_FRAC)))
        tr_runs += runs[:n_tr]; va_runs += runs[n_tr:n_tr + n_va]; te_runs += runs[n_tr + n_va:]
    xs_tr, xs_va, xs_te, ys_te, cs_te, e_tr, e_te = [], [], [], [], [], [], []
    for e in tr_runs + va_runs:
        v, y = load_run(owner_raw, e)
        x, _, any_anom = windows(v, y, TRAIN_STRIDE if e in tr_runs else WIN)
        x = x[any_anom == 0]                         # only fully-normal windows are used to learn 'normal'
        (xs_tr if e in tr_runs else xs_va).append(x)
        if e in tr_runs:
            e_tr += [e] * len(x)
    for e in te_runs:
        v, y = load_run(owner_raw, e)
        x, lab, any_anom = windows(v, y, WIN)
        keep = (lab == 1) | (any_anom == 0)          # drop windows that only touch an anomaly edge (ambiguous)
        xs_te.append(x[keep]); ys_te.append(lab[keep]); e_te += [e] * int(keep.sum())
        cs_te.append(np.where(lab[keep] == 1, e.split("/")[0] + "_fault", "normal"))
    return Prepared(np.concatenate(xs_tr), np.concatenate(xs_va), np.concatenate(xs_te), np.concatenate(ys_te),
                    np.concatenate(cs_te), np.array(e_tr), np.array(e_te),
                    meta={"split": f"by run: train {tr_runs[0]}..{tr_runs[-1]} ({len(tr_runs)}), "
                                   f"val {len(va_runs)} run(s), test {len(te_runs)} later run(s)",
                          "train_runs": tr_runs, "val_runs": va_runs, "test_runs": te_runs, "entities": entities})
