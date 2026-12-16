"""IoT security: N-BaIoT (9 commercial IoT devices, benign + Mirai / BASHLITE botnet traffic), UCI 442.

Leakage controls specific to this dataset:
  * rows are damped-window statistics over time, so neighbouring rows are near-copies: benign traffic is split in
    CONTIGUOUS blocks in recorded order (train | gap | val | gap | test), never at random;
  * BASHLITE tcp/udp captures are near-duplicates (~20 distinct rows per 20k): exact-duplicate rows are removed
    from the test set, and any test row identical to a training row is dropped;
  * devices are disjoint between the platform and the companies.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import Prepared, cap_rows, drop_test_duplicates_of_train, row_hashes

ZIP_URL = "https://archive.ics.uci.edu/static/public/442/detection+of+iot+botnet+attacks+n+baiot.zip"
_STREAMS = [("MI_dir", ["weight", "mean", "variance"]), ("H", ["weight", "mean", "variance"]),
            ("HH", ["weight", "mean", "std", "magnitude", "radius", "covariance", "pcc"]),
            ("HH_jit", ["weight", "mean", "variance"]), ("HpHp", ["weight", "mean", "std", "magnitude", "radius",
                                                                 "covariance", "pcc"])]
FEATURES = [f"{s}_L{l}_{st}" for s, stats in _STREAMS for l in ("5", "3", "1", "0.1", "0.01") for st in stats]
TRAIN, GAP, VAL = 0.60, 0.02, 0.10           # company benign blocks: 60% train | 2% gap | 10% val | 2% gap | 26% test
BASE_TRAIN = 0.85                            # platform devices: 85% train | 15% val (contiguous)
MAX_TRAIN_PER_DEVICE, MAX_ATTACK_PER_FILE = 20_000, 2_000
SHARED_FILES: list[str] = []


def download(raw: Path, entities: list[str]) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    if all(any(raw.glob(f"{e}__benign*.csv")) for e in entities):
        return
    z = raw / "nbaiot.zip"
    if not z.exists():
        tmp = raw / "nbaiot.zip.part"
        req = urllib.request.Request(ZIP_URL, headers={"User-Agent": "fedplatform-dataset-downloader"})
        with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 22):
                f.write(chunk)
        tmp.rename(z)
    with zipfile.ZipFile(z) as zf:
        for info in zf.infolist():
            parts = Path(info.filename).parts
            dev = next((e for e in entities if e in parts), None)
            if dev is None or info.is_dir():
                continue
            name = Path(info.filename).name
            out = raw / f"{dev}__{name}"
            if not out.exists():
                out.write_bytes(zf.read(info))
            if name.endswith(".rar"):   # attack captures ship as RAR; Windows' bsdtar (libarchive) can read them
                with tempfile.TemporaryDirectory(prefix="nbaiot_") as td:   # short path: Windows path-length limit
                    subprocess.run([_bsdtar(), "-xf", str(out), "-C", td], check=True)
                    kind = name.split("_")[0]          # gafgyt / mirai
                    for csv in Path(td).rglob("*.csv"):
                        shutil.move(str(csv), str(raw / f"{dev}__{kind}__{csv.name}"))
                out.unlink()


def _bsdtar() -> str:
    """libarchive tar reads RAR; on Windows it ships as System32\tar.exe (GNU tar from Git Bash cannot)."""
    import os
    import shutil
    win = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "tar.exe"
    return str(win) if win.exists() else (shutil.which("bsdtar") or "tar")


def entity_files(raw: Path, entity: str) -> list[Path]:
    return sorted(raw.glob(f"{entity}__*.csv"))


def _read(path: Path) -> np.ndarray:
    df = pd.read_csv(path)
    if df.shape[1] != len(FEATURES):
        raise ValueError(f"{path.name}: expected {len(FEATURES)} feature columns, got {df.shape[1]}")
    return df.to_numpy(dtype=np.float32)


def _attack_name(path: Path) -> str:
    stem = path.stem.split("__", 1)[1]              # e.g. gafgyt__combo  or mirai__udp
    return stem.replace("__", "_").replace(".", "_")


def featurize(owner_raw: Path, entities: list[str], role: str, test_entities: list[str] | None = None) -> Prepared:
    xs_tr, xs_va, xs_te, ys_te, cs_te, e_tr, e_te, t_max, t_min = [], [], [], [], [], [], [], {}, {}
    sel: list = []
    for k, dev in enumerate(entities):
        benign = _read(next(owner_raw.glob(f"{dev}__benign*.csv")))
        n = len(benign)
        if role == "base":
            cut = int(n * BASE_TRAIN)
            tr, va = benign[:cut], benign[cut:]
        else:
            a, b = int(n * TRAIN), int(n * (TRAIN + GAP))
            c, d = int(n * (TRAIN + GAP + VAL)), int(n * (TRAIN + 2 * GAP + VAL))
            tr, va, te_b = benign[:a], benign[b:c], benign[d:]
            t_max[dev], t_min[dev] = a - 1, d
        tr = cap_rows(tr, MAX_TRAIN_PER_DEVICE, k)
        xs_tr.append(tr); xs_va.append(va); e_tr += [dev] * len(tr)
        if role == "base":   # selection set: validation benign + this platform device's own attack captures
            parts, cats = [va], ["normal"] * len(va)
            for f in sorted(owner_raw.glob(f"{dev}__*.csv")):
                if "benign" not in f.name:
                    x = cap_rows(_read(f), MAX_ATTACK_PER_FILE // 2, 200 + k)
                    parts.append(x); cats += [_attack_name(f)] * len(x)
            x = np.concatenate(parts)
            _, first = np.unique(row_hashes(x), return_index=True)
            keep = np.sort(first)
            sel.append((x[keep], np.array(cats)[keep]))
        if role == "company":
            parts, cats = [te_b], ["normal"] * len(te_b)
            for f in sorted(owner_raw.glob(f"{dev}__*.csv")):
                if "benign" in f.name:
                    continue
                x = cap_rows(_read(f), MAX_ATTACK_PER_FILE, 100 + k)
                parts.append(x); cats += [_attack_name(f)] * len(x)
            x = np.concatenate(parts)
            y = np.array([0 if c == "normal" else 1 for c in cats], dtype=np.int64)
            _, first = np.unique(row_hashes(x), return_index=True)   # exact duplicates inside the test set
            keep = np.sort(first)
            xs_te.append(x[keep]); ys_te.append(y[keep]); cs_te.append(np.array(cats)[keep]); e_te += [dev] * len(keep)
    p = Prepared(np.concatenate(xs_tr), np.concatenate(xs_va), ent_train=np.array(e_tr), t_train_max=t_max,
                 t_test_min=t_min, meta={"entities": entities, "split": (
                     "per device, contiguous in recorded order: 85% train | 15% val" if role == "base" else
                     "per device, contiguous: 60% train | gap | 10% val | gap | last 26% + attack captures = test")})
    if role == "base":
        p.x_sel = np.concatenate([x for x, _ in sel])
        p.cat_sel = np.concatenate([c for _, c in sel])
        p.y_sel = (p.cat_sel != "normal").astype(np.int64)
    if role == "company":
        p.x_test, p.y_test = np.concatenate(xs_te), np.concatenate(ys_te)
        p.cat_test, p.ent_test = np.concatenate(cs_te), np.array(e_te)
        p.meta["test_duplicates_of_train_removed"] = drop_test_duplicates_of_train(p)
    return p
