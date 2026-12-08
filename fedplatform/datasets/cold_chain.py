"""Cold chain: Revco UxF70086V ultra-low-temperature freezers, Danish National Biobank (real, 1-minute data).

Download: the figshare archive is 9.8 GB, so we read single freezers out of it with HTTP range requests
(~105 MB per freezer) instead of downloading the whole zip.

Featurization (per freezer, per hour): 9 refrigeration-cycle temperatures + mains voltage -> 6 window statistics
each, plus 1st/2nd-stage compressor duty cycle and door-open fraction from the controller state bits.
Labels come from SERVICE REPORTS (fault_summary_R1.xlsx), never from the sensor columns.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import Prepared, cap_rows, stat_names, summarise

FIGSHARE_FILE = "https://ndownloader.figshare.com/files/43219173"
ZIP_SIZE = 9802967249
ZIP_PREFIX = "data/dataset/"
TEMPS = ["RTD", "1st Suc.", "Cond. Air In", "Evap. In", "Evap. Out", "2nd Suc.", "Chil. water In", "2nd Sump", "H.E."]
CHANNELS = TEMPS + ["Mains Voltage"]
FEATURES = stat_names([c.replace(" ", "_").replace(".", "") for c in CHANNELS]) + \
    ["compressor1_duty", "compressor2_duty", "door_open_frac"]

SPLIT_DATE = pd.Timestamp("2021-01-01")   # companies: train before, test after (rule 2)
TEST_GAP = pd.Timedelta(days=7)           # no test window within a week of the split
VAL_FRAC = 0.15                           # last 15% of each freezer's training period = validation
FAULT_LEAD = pd.Timedelta(days=14)        # anomaly = 14 days before the service date (+1 day)
CLEAR = pd.Timedelta(days=45)             # normal = > 45 days from ANY service report
IGNORED_CATEGORIES = {"Data missing", "Wrong setpoint", "High condensation (No fix)"}
MIN_READINGS = 50                         # an hour needs >= 50 of 60 readings
MAX_BASE_TRAIN = 120_000


class _RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file using HTTP Range requests."""

    def __init__(self, url: str, size: int):
        self.url, self.size, self.pos = url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}",
                                                         "User-Agent": "fedplatform-dataset-downloader"})
        for attempt in range(5):
            try:
                data = urllib.request.urlopen(req, timeout=120).read()
                break
            except Exception:
                if attempt == 4:
                    raise
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def download(raw: Path, entities: list[str]) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    want = {"fault_summary_R1.xlsx": ZIP_PREFIX + "fault_summary_R1.xlsx"}
    for e in entities:
        want[f"{e}_temp.parquet"] = f"{ZIP_PREFIX}Revco/{e}_temp.parquet"
    todo = {k: v for k, v in want.items() if not (raw / k).exists()}
    if not todo:
        return
    zf = zipfile.ZipFile(io.BufferedReader(_RangeFile(FIGSHARE_FILE, ZIP_SIZE), 1 << 22))
    for name, member in todo.items():
        print(f"  cold_chain: fetching {member} ...", flush=True)
        tmp = raw / (name + ".part")
        with zf.open(member) as src, open(tmp, "wb") as dst:
            while chunk := src.read(1 << 22):
                dst.write(chunk)
        tmp.rename(raw / name)


def entity_files(raw: Path, entity: str) -> list[Path]:
    return [raw / f"{entity}_temp.parquet"]


SHARED_FILES = ["fault_summary_R1.xlsx"]  # copied to every owner (service-report labels for its own freezers)


def _faults(raw: Path, freezer: str) -> tuple[list[pd.Timestamp], list[tuple[pd.Timestamp, str]]]:
    f = pd.read_excel(raw / "fault_summary_R1.xlsx", sheet_name="freezer_faults_info")
    f = f[f["freezer_id"].astype(str) == freezer]
    all_dates = [pd.Timestamp(d) for d in f["registered_date"]]
    faults = [(pd.Timestamp(d), str(c).replace(" (No fix)", "")) for d, c in
              zip(f["registered_date"], f["Fault categories"]) if c not in IGNORED_CATEGORIES]
    return all_dates, faults


def _grid(raw: Path, freezer: str):
    """-> per-hour minute grids: values (n, 60, C) and state bits (n, 60, 3), hour starts, readings per hour."""
    df = pd.read_parquet(raw / f"{freezer}_temp.parquet", columns=["Datetime"] + CHANNELS + ["State"])
    df = df.drop_duplicates("Datetime").sort_values("Datetime")
    df = df[df["Mains Voltage"] > 150]                         # freezer unplugged / logger artefact: not operation
    df = df.assign(minute=df["Datetime"].dt.floor("min")).drop_duplicates("minute")
    hour = df["minute"].dt.floor("h")
    slot = ((df["minute"] - hour).dt.total_seconds() // 60).astype(int).to_numpy()
    hours, inv = np.unique(hour.to_numpy(), return_inverse=True)
    counts = np.bincount(inv, minlength=len(hours))
    grid = np.full((len(hours), 60, len(CHANNELS)), np.nan)
    grid[inv, slot] = df[CHANNELS].to_numpy(dtype=np.float64)
    state = df["State"].to_numpy(dtype=np.int64)
    bits = np.full((len(hours), 60, 3), np.nan)
    bits[inv, slot] = np.stack([(state >> 0) & 1, (state >> 1) & 1, (state >> 4) & 1], 1)
    ok = counts >= MIN_READINGS
    grid, bits, hours = grid[ok], bits[ok], hours[ok]
    for g in (grid, bits):   # fill the few (<= 10) missing minutes of a kept hour with that hour's mean
        gap = np.where(np.isnan(g))
        g[gap] = np.nanmean(g, axis=1)[gap[0], gap[2]]
    return grid, bits, pd.DatetimeIndex(hours)


def _features(grid: np.ndarray, bits: np.ndarray) -> np.ndarray:
    return np.concatenate([summarise(grid), bits.mean(1)], 1).astype(np.float32)


def hourly(raw: Path, freezer: str) -> tuple[np.ndarray, pd.DatetimeIndex]:
    grid, bits, hours = _grid(raw, freezer)
    return _features(grid, bits), hours


# ---- physically motivated fault injection (EVALUATION ONLY, applied to real held-out hours) ----
# Parameters were fixed before any model was evaluated on them; severities are drawn per injected hour.
FAULTS = ["door_left_open", "refrigerant_leak", "compressor2_failure", "condenser_fouling", "stuck_sensor",
          "power_disturbance"]
INJECT_FRAC = 0.04
_I = {c: i for i, c in enumerate(CHANNELS)}


def inject(grid: np.ndarray, bits: np.ndarray, kind: str, rng: np.random.Generator):
    """Modify one hour (60 x C minute grid, 60 x 3 bits) in place to look like the start of a fault."""
    t = np.arange(60) / 59.0                     # ramp 0 -> 1 across the hour
    s = rng.uniform(0.5, 1.0)                    # severity
    if kind == "door_left_open":                 # cabinet and evaporator warm up, door bit set
        start = rng.integers(0, 30)
        ramp = np.clip((np.arange(60) - start) / (60 - start), 0, 1)
        grid[:, _I["RTD"]] += 6 * s * ramp
        grid[:, _I["Evap. In"]] += 3 * s * ramp
        grid[:, _I["Evap. Out"]] += 3 * s * ramp
        bits[start:, 2] = 1
        bits[start:, 0] = bits[start:, 1] = 1    # compressors run flat out
    elif kind == "refrigerant_leak":             # suction temperatures rise, compressors run continuously, slow warming
        grid[:, _I["1st Suc."]] += 6 * s
        grid[:, _I["2nd Suc."]] += 8 * s
        grid[:, _I["H.E."]] += 4 * s
        grid[:, _I["RTD"]] += 1.0 * s * t
        bits[:, 0] = bits[:, 1] = 1
    elif kind == "compressor2_failure":          # 2nd stage stops: its suction drifts up, cabinet warms
        bits[:, 1] = 0
        grid[:, _I["2nd Suc."]] += 25 * s * t
        grid[:, _I["2nd Sump"]] -= 6 * s * t
        grid[:, _I["RTD"]] += 3 * s * t
        grid[:, _I["Evap. In"]] += 4 * s * t
    elif kind == "condenser_fouling":            # heat rejection worse: hot side runs warmer, longer duty
        for c in ("Cond. Air In", "2nd Sump", "H.E."):
            grid[:, _I[c]] += 5 * s
        bits[:, 0] = np.maximum(bits[:, 0], (rng.random(60) < 0.8 * s))
    elif kind == "stuck_sensor":                 # cabinet probe freezes at one value
        grid[:, _I["RTD"]] = grid[rng.integers(0, 10), _I["RTD"]]
    elif kind == "power_disturbance":            # brown-out with fluctuation
        grid[:, _I["Mains Voltage"]] *= 1 - 0.15 * s
        grid[:, _I["Mains Voltage"]] += rng.normal(0, 4 * s, 60)


def _standardise(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per-freezer standardisation using that freezer's own TRAINING normals (local preprocessing)."""
    mu, sd = ref.mean(0), ref.std(0)
    return ((x - mu) / np.where(sd > 1e-6, sd, 1.0)).astype(np.float32)


def label_hours(hours: pd.DatetimeIndex, all_dates, faults):
    """-> y (1 anomaly / 0 normal / -1 ambiguous, dropped) and fault category per hour, from service reports."""
    y = np.zeros(len(hours), dtype=np.int64)
    cat = np.array(["normal"] * len(hours), dtype=object)
    for d in all_dates:   # anything near ANY service visit is ambiguous unless it is in a fault window below
        y[(hours >= d - CLEAR) & (hours <= d + CLEAR)] = -1
    for d, c in faults:
        m = (hours >= d - FAULT_LEAD) & (hours < d + pd.Timedelta(days=1))
        y[m], cat[m] = 1, c
    return y, cat


def featurize(owner_raw: Path, entities: list[str], role: str, test_entities: list[str] | None = None) -> Prepared:
    """Train/val: real pre-2021 hours far from any service visit. Company test: real post-2021 hours far from any
    service visit, of which INJECT_FRAC get an injected fault (primary labels). Secondary set (x_aux/y_aux): real
    post-2021 hours labelled from service reports (noisy, day-resolution labels)."""
    xs_tr, xs_va, xs_te, ys_te, cs_te, e_tr, e_te, xa, ya = [], [], [], [], [], [], [], [], []
    sel_x, sel_c = [], []
    t_tr_max, t_te_min = {}, {}
    for k, fz in enumerate(entities):
        grid, bits, hours = _grid(owner_raw, fz)
        x = _features(grid, bits)
        y, _ = label_hours(hours, *_faults(owner_raw, fz))
        normal_tr = np.where((hours < SPLIT_DATE) & (y == 0))[0]
        n_va = int(len(normal_tr) * VAL_FRAC)
        tr, va = normal_tr[:len(normal_tr) - n_va], normal_tr[len(normal_tr) - n_va:]   # time-ordered
        ref = x[tr]
        xs_tr.append(_standardise(x[tr], ref)); xs_va.append(_standardise(x[va], ref)); e_tr += [fz] * len(tr)
        t_tr_max[fz] = str(hours[normal_tr].max()) if len(normal_tr) else None
        if role != "company":   # platform selection set: its validation hours, 10% with an injected fault
            rng = np.random.default_rng(9000 + k)
            g, b = grid[va].copy(), bits[va].copy()
            cats = np.array(["normal"] * len(va), dtype=object)
            for j, i in enumerate(rng.choice(len(va), int(len(va) * 0.10), replace=False)):
                inject(g[i], b[i], FAULTS[j % len(FAULTS)], rng)
                cats[i] = FAULTS[j % len(FAULTS)]
            sel_x.append(_standardise(_features(g, b), ref)); sel_c.append(cats.astype(str))
            continue
        test_period = hours >= SPLIT_DATE + TEST_GAP
        te = np.where(test_period & (y == 0))[0]
        rng = np.random.default_rng(7000 + k)
        chosen = rng.choice(len(te), int(len(te) * INJECT_FRAC), replace=False)
        cats = np.array(["normal"] * len(te), dtype=object)
        g, b = grid[te].copy(), bits[te].copy()
        for j, i in enumerate(chosen):
            kind = FAULTS[j % len(FAULTS)]
            inject(g[i], b[i], kind, rng)
            cats[i] = kind
        xs_te.append(_standardise(_features(g, b), ref)); ys_te.append((cats != "normal").astype(np.int64))
        cs_te.append(cats.astype(str)); e_te += [fz] * len(te)
        t_te_min[fz] = str(hours[te].min()) if len(te) else None
        real = np.where(test_period & (y >= 0))[0]
        xa.append(_standardise(x[real], ref)); ya.append(y[real])
    x_tr, x_va = np.concatenate(xs_tr), np.concatenate(xs_va)
    ent_tr = np.array(e_tr)
    if role == "base":
        x_tr, ent_tr = cap_rows(x_tr, MAX_BASE_TRAIN, 0, ent_tr)
    p = Prepared(x_tr, x_va, ent_train=ent_tr, t_train_max=t_tr_max, t_test_min=t_te_min,
                 meta={"split": f"train/val before {SPLIT_DATE.date()}, test from {(SPLIT_DATE + TEST_GAP).date()}",
                       "entities": entities, "preprocessing": "per-freezer standardisation on its own training hours"})
    if role == "base":
        p.x_sel, p.cat_sel = np.concatenate(sel_x), np.concatenate(sel_c)
        p.y_sel = (p.cat_sel != "normal").astype(np.int64)
    if role == "company":
        p.x_test, p.y_test = np.concatenate(xs_te), np.concatenate(ys_te)
        p.cat_test, p.ent_test = np.concatenate(cs_te), np.array(e_te)
        p.x_aux, p.y_aux = np.concatenate(xa), np.concatenate(ya)
        p.meta.update(test_labels=f"{INJECT_FRAC:.0%} of real held-out hours with an injected fault "
                                  f"({', '.join(FAULTS)})",
                      aux_labels="real service-report fault windows (14 days before the service date)",
                      aux_rows=int(len(p.y_aux)), aux_anomalies=int(p.y_aux.sum()))
    return p
