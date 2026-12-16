"""Turn a company's own raw CSV into the cohort's feature schema - locally, before any training.

Two input modes:
  timeseries - one row per sample, one column per sensor. The company maps each cohort channel to one of
               its columns; rows are cut into non-overlapping windows of `window` samples and summarised.
  features   - the CSV already holds the cohort's feature vectors (e.g. the 115 N-BaIoT features).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .domains import COHORT_SCHEMAS, DOMAIN_CHANNELS, STATS, WINDOW, summarise


class AdapterError(ValueError):
    pass


def channels_for(cohort: str) -> list[str] | None:
    """Channels a cohort expects, or None when the cohort takes pre-computed feature vectors."""
    if cohort in DOMAIN_CHANNELS:
        return list(DOMAIN_CHANNELS[cohort])
    if cohort == "universal":
        return [f"slot{i}" for i in range(6)]
    return None


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


ALIASES = {"humidity": {"rh", "hum"}, "vibration": {"vib"}, "temp": {"temperature", "tmp"},
           "current": {"amp", "amps", "a"}, "pressure": {"press", "psi", "bar"}, "door": {"doors"},
           "ambient": {"amb", "outside"}, "compressor": {"comp"}, "power": {"pwr"}}


def _tokens(s: str) -> set[str]:
    s = re.sub(r"([a-z])([A-Z])", r" ", s)  # SpindleTemp -> Spindle Temp
    return {t for t in re.split(r"[^a-z0-9]+", s.lower()) if t}


def _match(ch_tok: str, col_toks: set[str]) -> bool:
    names = {ch_tok} | ALIASES.get(ch_tok, set())
    return any(c in names or (len(c) >= 3 and any(n.startswith(c) for n in names)) for c in col_toks)


def suggest_mapping(channels: list[str], columns: list[str]) -> dict[str, str | None]:
    """Best-effort column guess per channel (token/alias match, globally best-first). Always user-editable."""
    cand = []
    for ch in channels:
        ch_toks = [t for t in ch.lower().split("_") if len(t) > 1 or t == "c"]
        ch_toks = [t for t in ch_toks if t != "c"] or ch_toks
        for col in columns:
            score = sum(_match(t, _tokens(col)) for t in ch_toks)
            if _norm(col) == _norm(ch):
                score += 10
            if score:
                cand.append((score, ch, col))
    cand.sort(key=lambda t: -t[0])
    out: dict[str, str | None] = {ch: None for ch in channels}
    used: set[str] = set()
    for score, ch, col in cand:
        if out[ch] is None and col not in used:
            out[ch], _ = col, used.add(col)
    return out


def _labels(df: pd.DataFrame, label_col: str | None) -> np.ndarray | None:
    if not label_col:
        return None
    if label_col not in df.columns:
        raise AdapterError(f"label column '{label_col}' not in CSV")
    y = pd.to_numeric(df[label_col], errors="coerce")
    if y.isna().any() or not set(y.unique()) <= {0, 1}:
        raise AdapterError("label column must hold only 0 (normal) and 1 (anomaly)")
    return y.to_numpy(dtype=np.int64)


def from_timeseries(df: pd.DataFrame, cohort: str, mapping: dict[str, str], window: int = WINDOW,
                    label_col: str | None = None, time_col: str | None = None,
                    max_nan_frac: float = 0.2):
    """Returns (x[n_windows, n_features], y, report). A window is anomalous if any of its rows is labelled 1."""
    channels = channels_for(cohort)
    if channels is None:
        raise AdapterError(f"cohort '{cohort}' takes pre-computed features, use from_features")
    missing = [c for c in channels if not mapping.get(c)]
    if missing:
        raise AdapterError(f"unmapped channels: {missing}")
    cols = [mapping[c] for c in channels]
    if len(set(cols)) != len(cols):
        raise AdapterError("the same CSV column is mapped to two channels")
    absent = [c for c in cols + ([time_col] if time_col else []) if c not in df.columns]
    if absent:
        raise AdapterError(f"columns not in CSV: {absent}")
    if time_col:
        df = df.sort_values(time_col, kind="stable")
    y_rows = _labels(df, label_col)
    raw = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64, copy=True)
    raw[~np.isfinite(raw)] = np.nan
    n_win = len(raw) // window
    if n_win < 10:
        raise AdapterError(f"only {n_win} windows of {window} rows; need at least 10 (have {len(raw)} rows)")
    w = raw[: n_win * window].reshape(n_win, window, len(cols))
    nan_frac = np.isnan(w).mean(axis=(1, 2))
    keep = nan_frac <= max_nan_frac
    w = w[keep]
    for i in range(len(w)):  # fill short gaps by linear interpolation within the window
        for c in range(w.shape[2]):
            col = w[i, :, c]
            bad = np.isnan(col)
            if bad.any():
                if bad.all():
                    col[:] = np.nan
                else:
                    col[bad] = np.interp(np.where(bad)[0], np.where(~bad)[0], col[~bad])
    ok = ~np.isnan(w).any(axis=(1, 2))
    w = w[ok]
    if len(w) < 10:
        raise AdapterError("fewer than 10 usable windows after dropping windows with too many missing values")
    y = None
    if y_rows is not None:
        y = y_rows[: n_win * window].reshape(n_win, window).max(1)[keep][ok]
    x = summarise(w).astype(np.float32)
    rep = {"rows": int(len(df)), "windows_total": int(n_win), "windows_used": int(len(w)),
           "windows_dropped_missing": int(n_win - len(w)), "window": window,
           "labelled": y is not None, "anomalous_windows": int(y.sum()) if y is not None else None}
    return x, (y if y is not None else np.zeros(len(x), dtype=np.int64)), rep


def from_features(df: pd.DataFrame, cohort: str, label_col: str | None = None):
    """CSV already holds the cohort's feature vectors. Match by name, else by position if the count fits."""
    names = COHORT_SCHEMAS[cohort]
    y = _labels(df, label_col)
    cand = [c for c in df.columns if c != label_col and c not in ("attack_category", "_source_file", "_source_row")]
    if all(n in df.columns for n in names):
        cols, how = names, "by name"
    elif len(cand) == len(names):
        cols, how = cand, "by position"
    else:
        raise AdapterError(f"cohort '{cohort}' needs {len(names)} feature columns; CSV offers {len(cand)}")
    x = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64, copy=True)
    if not np.isfinite(x).all():
        raise AdapterError("feature columns contain missing or non-finite values")
    return x.astype(np.float32), (y if y is not None else np.zeros(len(x), dtype=np.int64)), \
        {"rows": int(len(df)), "windows_used": int(len(df)), "matched": how, "labelled": y is not None,
         "anomalous_windows": int(y.sum()) if y is not None else None}
