"""Real-data pipeline: download -> partition (platform vs each company) -> featurize locally.

Folder layout (all under data/, git-ignored):
  data/raw/<domain>/...                 downloads (the "internet")
  data/platform/<domain>/raw/...        the host's own public base partition (used to pre-train base models)
  data/companies/<company_id>/raw/...   one company's private files; only that company's app reads them

Each domain module provides:
  FEATURES                          list of feature names
  download(raw_dir)                 fetch the public files
  entity_files(raw_dir, entity)     files that belong to one entity (moved into the owner's folder)
  featurize(owner_raw_dir, entities, role) -> Prepared   (role = "base" or "company")
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _data_root() -> Path:
    """data/ folder. FEDPLAT_DATA overrides it. On Windows the extended-length prefix lifts the 260-character
    path limit, which deep checkouts plus long dataset file names otherwise hit."""
    p = Path(os.environ.get("FEDPLAT_DATA") or ROOT / "data").resolve()
    if os.name == "nt" and not str(p).startswith("\\\\?\\"):
        p = Path("\\\\?\\" + str(p))
    return p


DATA = _data_root()


def raw_dir(domain: str) -> Path:
    return DATA / "raw" / domain


def platform_dir(domain: str) -> Path:
    return DATA / "platform" / domain


def company_dir(company_id: str) -> Path:
    return DATA / "companies" / company_id


def module(domain: str):
    return importlib.import_module(f"fedplatform.datasets.{domain}")


@dataclass
class Prepared:
    """One owner's featurized data. Train/val are NORMAL only (anomaly detectors learn 'normal')."""
    x_train: np.ndarray
    x_val: np.ndarray
    x_test: np.ndarray | None = None
    y_test: np.ndarray | None = None
    cat_test: np.ndarray | None = None      # anomaly type per test row ("normal" for normals)
    ent_train: np.ndarray | None = None     # entity id per row (for the leakage audit)
    ent_test: np.ndarray | None = None
    x_sel: np.ndarray | None = None         # platform only: labelled MODEL-SELECTION set (platform-owned entities)
    y_sel: np.ndarray | None = None
    cat_sel: np.ndarray | None = None
    x_aux: np.ndarray | None = None         # optional secondary evaluation set (e.g. real but noisy fault labels)
    y_aux: np.ndarray | None = None
    t_train_max: dict = field(default_factory=dict)  # entity -> last training timestamp/order (audit rule 2)
    t_test_min: dict = field(default_factory=dict)   # entity -> first test timestamp/order
    meta: dict = field(default_factory=dict)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: v for k, v in self.__dict__.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(path, **arrays)
        path.with_suffix(".json").write_text(json.dumps(
            {"t_train_max": self.t_train_max, "t_test_min": self.t_test_min, "meta": self.meta}, indent=1, default=str))

    @classmethod
    def load(cls, path: Path) -> "Prepared":
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        side = json.loads(path.with_suffix(".json").read_text())
        return cls(**arrays, **side)

    def summary(self) -> dict:
        s = {"train_rows": int(len(self.x_train)), "val_rows": int(len(self.x_val)),
             "features": int(self.x_train.shape[1])}
        if self.y_test is not None:
            s.update(test_rows=int(len(self.y_test)), test_anomalies=int(self.y_test.sum()),
                     test_normals=int((self.y_test == 0).sum()))
            if self.cat_test is not None:
                cats, n = np.unique(self.cat_test[self.y_test == 1], return_counts=True)
                s["anomaly_types"] = {str(c): int(k) for c, k in zip(cats, n)}
        if self.y_sel is not None:
            s.update(selection_rows=int(len(self.y_sel)), selection_anomalies=int(self.y_sel.sum()))
        return {**s, **self.meta}


STATS = ["mean", "std", "min", "max", "slope", "mad"]


def summarise(windows: np.ndarray) -> np.ndarray:
    """(n, T, C) windows without NaN -> (n, C*6) statistics: mean, std, min, max, slope, mean |diff|."""
    n, T, C = windows.shape
    t = np.arange(T, dtype=np.float64)
    t = (t - t.mean()) / (t.std() + 1e-12)
    mean = windows.mean(1)
    std = windows.std(1)
    mn, mx = windows.min(1), windows.max(1)
    slope = (windows * t[None, :, None]).mean(1) / (t * t).mean()
    mad = np.abs(np.diff(windows, axis=1)).mean(1)
    return np.stack([mean, std, mn, mx, slope, mad], axis=2).reshape(n, C * 6)


def stat_names(channels: list[str]) -> list[str]:
    return [f"{c}__{s}" for c in channels for s in STATS]


def row_hashes(x: np.ndarray) -> np.ndarray:
    """Hash of each feature row (float32-rounded) for duplicate detection."""
    x = np.ascontiguousarray(np.round(x.astype(np.float64), 6).astype(np.float32))
    return np.array([hashlib.blake2b(r.tobytes(), digest_size=8).hexdigest() for r in x])


def drop_test_duplicates_of_train(p: Prepared) -> int:
    """Rule 5: remove test rows whose exact feature vector also occurs in train/val."""
    if p.x_test is None or len(p.x_test) == 0:
        return 0
    seen = set(row_hashes(p.x_train)) | set(row_hashes(p.x_val))
    keep = np.array([h not in seen for h in row_hashes(p.x_test)])
    removed = int((~keep).sum())
    for k in ("x_test", "y_test", "cat_test", "ent_test"):
        v = getattr(p, k)
        if v is not None:
            setattr(p, k, v[keep])
    return removed


def cap_rows(x: np.ndarray, n: int, seed: int, *others):
    """Random subsample to at most n rows (same rows for the companion arrays)."""
    if len(x) <= n:
        return (x, *others) if others else x
    idx = np.sort(np.random.default_rng(seed).choice(len(x), n, replace=False))
    return (x[idx], *[o[idx] if o is not None else None for o in others]) if others else x[idx]
