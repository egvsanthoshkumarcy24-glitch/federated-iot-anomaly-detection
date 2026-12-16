"""Healthcare: MIT-BIH Arrhythmia Database (real ambulatory ECG, 360 Hz, cardiologist beat annotations).

Inter-patient protocol (de Chazal 2004): the platform's base model uses DS1 patients, hospitals hold DS2 patients.
Inside a hospital, test patients are different people from training patients (rule 1 at patient level), which
avoids the well-known leak where beats of the same patient end up in train and test.

Beat features: lead MLII, 0.5-40 Hz band-pass, 0.25 s before to 0.40 s after the R peak, decimated x3 (78 samples,
baseline-removed) + RR features (pre-RR, post-RR, pre-RR / local mean of the previous 10, post/pre).
R-peak positions come from the annotation files (standard for this benchmark; a deployment would use a QRS detector).
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from . import Prepared, cap_rows

ZIP_URL = "https://physionet.org/static/published-projects/mitdb/mit-bih-arrhythmia-database-1.0.0.zip"
FS, PRE, POST, DEC = 360, 90, 144, 3
NORMAL, SVEB, VEB, FUSION = set("NLRej"), set("AaJS"), set("VE"), set("F")
FEATURES = [f"ecg_{i}" for i in range((PRE + POST) // DEC)] + ["rr_pre", "rr_post", "rr_pre_local", "rr_post_pre"]
VAL_FRAC = 0.15
MAX_BASE_TRAIN, MAX_COMPANY_TRAIN = 60_000, 30_000
SHARED_FILES: list[str] = []


def download(raw: Path, entities: list[str]) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    if all((raw / f"{e}.dat").exists() for e in entities):
        return
    z = raw / "mitdb.zip"
    if not z.exists():
        req = urllib.request.Request(ZIP_URL, headers={"User-Agent": "fedplatform-dataset-downloader"})
        z.write_bytes(urllib.request.urlopen(req, timeout=600).read())
    with zipfile.ZipFile(z) as zf:
        for info in zf.infolist():
            name = Path(info.filename).name
            stem, _, ext = name.partition(".")
            if stem in entities and ext in ("dat", "hea", "atr"):
                (raw / name).write_bytes(zf.read(info))


def entity_files(raw: Path, entity: str) -> list[Path]:
    return [raw / f"{entity}.{ext}" for ext in ("dat", "hea", "atr")]


def _bandpass(sig: np.ndarray) -> np.ndarray:
    from scipy.signal import butter, filtfilt
    b, a = butter(3, [0.5 / (FS / 2), 40 / (FS / 2)], btype="band")
    return filtfilt(b, a, sig)


def beats(raw: Path, record: str):
    """-> x (n_beats, 82), y (0 normal / 1 arrhythmia), category, beat sample index (time order)."""
    import wfdb
    rec = wfdb.rdrecord(str(raw / record))
    lead = rec.sig_name.index("MLII")
    sig = _bandpass(rec.p_signal[:, lead])
    ann = wfdb.rdann(str(raw / record), "atr")
    is_beat = np.array([s in NORMAL | SVEB | VEB | FUSION | {"Q", "/", "f"} for s in ann.symbol])
    pos, sym = ann.sample[is_beat], np.array(ann.symbol)[is_beat]
    rr = np.diff(pos) / FS
    xs, ys, cats, idx = [], [], [], []
    for i in range(1, len(pos) - 1):
        s, c = pos[i], sym[i]
        if c not in NORMAL | SVEB | VEB | FUSION or s - PRE < 0 or s + POST > len(sig):
            continue
        w = sig[s - PRE:s + POST]
        w = (w - np.median(w))[::DEC]
        pre, post = rr[i - 1], rr[i]
        local = rr[max(0, i - 11):i - 1].mean() if i > 1 else pre
        xs.append(np.concatenate([w, [pre, post, pre / local, post / pre]]))
        ys.append(0 if c in NORMAL else 1)
        cats.append("normal" if c in NORMAL else "supraventricular" if c in SVEB else
                    "ventricular" if c in VEB else "fusion")
        idx.append(s)
    return np.array(xs, np.float32), np.array(ys, np.int64), np.array(cats), np.array(idx)


def featurize(owner_raw: Path, entities: list[str], role: str, test_entities: list[str] | None = None) -> Prepared:
    if role == "base":   # patient-disjoint validation: last 4 base patients
        tr_p, va_p = entities[:-4], entities[-4:]
        xtr, etr = [], []
        for r in tr_p:
            x, y, _, _ = beats(owner_raw, r)
            xtr.append(x[y == 0]); etr += [r] * int((y == 0).sum())
        xva = [beats(owner_raw, r) for r in va_p]
        x_tr, ent = cap_rows(np.concatenate(xtr), MAX_BASE_TRAIN, 0, np.array(etr))
        p = Prepared(x_tr, np.concatenate([x[y == 0] for x, y, _, _ in xva]), ent_train=ent,
                     meta={"split": f"train patients {len(tr_p)}, validation patients {va_p} (patient-disjoint)",
                           "entities": entities, "selection": "all annotated beats of the 4 validation patients"})
        p.x_sel = np.concatenate([x for x, _, _, _ in xva])
        p.y_sel = np.concatenate([y for _, y, _, _ in xva])
        p.cat_sel = np.concatenate([c for _, _, c, _ in xva])
        return p
    test_entities = test_entities or entities[-3:]
    tr_p = [e for e in entities if e not in test_entities]
    xtr, xva, etr, t_max = [], [], [], {}
    for r in tr_p:   # normal beats only; last 15% of each training patient's record = validation (time-ordered)
        x, y, _, s = beats(owner_raw, r)
        n = np.where(y == 0)[0]
        cut = len(n) - int(len(n) * VAL_FRAC)
        xtr.append(x[n[:cut]]); xva.append(x[n[cut:]]); etr += [r] * cut
        t_max[r] = int(s[n[cut - 1]])
    xte, yte, cte, ete = [], [], [], []
    for r in test_entities:
        x, y, c, _ = beats(owner_raw, r)
        xte.append(x); yte.append(y); cte.append(c); ete += [r] * len(y)
    x_tr, ent = cap_rows(np.concatenate(xtr), MAX_COMPANY_TRAIN, 0, np.array(etr))
    return Prepared(x_tr, np.concatenate(xva), np.concatenate(xte), np.concatenate(yte), np.concatenate(cte),
                    ent, np.array(ete), t_train_max=t_max,
                    meta={"split": f"train patients {tr_p}, unseen test patients {test_entities}",
                          "train_patients": tr_p, "test_patients": test_entities, "entities": entities})
