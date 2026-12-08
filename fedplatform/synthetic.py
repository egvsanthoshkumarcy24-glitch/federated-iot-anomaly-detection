"""Synthetic company data for live demos.

A synthetic company is a fictional "site" in a domain. Its data is generated in the domain's own feature space, so
the domain's real base model can be trained on it, but it contains no real company's data:

  * NORMAL rows start from the platform's own normal rows (data/platform/<domain>, which the host owns), then get a
    per-site transformation: a feature-wise offset and gain (different sensors, calibration, climate, load) plus
    measurement noise. The base model has never seen this site, so local training has something real to learn.
  * ANOMALY rows (test only, about 8%) are site-normal rows with one of four injected fault patterns:
      spike        a few sensors jump far out of range
      drift        the whole reading slowly walks off along one direction
      stuck        a group of sensors freezes at a constant value
      noise burst  readings become erratic
  * Train and validation are normal only; test rows are drawn from different platform rows than train rows, and
    every batch uses fresh noise, so no test row repeats a training row.

Each call with a new `batch` number simulates a new batch of data arriving at the site.
"""
from __future__ import annotations

import numpy as np

from .datasets import Prepared, platform_dir

ANOMALY_TYPES = ("spike", "drift", "stuck sensor", "noise burst")
MIX, WARP = 0.35, 0.6       # how differently this site's sensors relate to each other (cross-sensor mixing, non-linearity)


def site_profile(domain: str, seed: int) -> dict:
    """The site's fixed character (same for every batch of the same company)."""
    r = np.random.default_rng(seed)
    z = np.load(platform_dir(domain) / "prepared.npz")
    dim = z["x_train"].shape[1]
    rank = max(2, dim // 12)
    mix = np.eye(dim) + r.normal(0, 1, (dim, rank)) @ r.normal(0, 1, (rank, dim)) * (MIX / np.sqrt(rank * dim)) * np.sqrt(dim)
    pairs = r.integers(0, dim, (dim, 2))
    return {"shift": r.normal(0, 0.45, dim), "gain": np.exp(r.normal(0, 0.15, dim)), "noise": float(r.uniform(.12, .2)),
            "mix": mix, "pairs": pairs, "warp": float(WARP)}


def generate(domain: str, seed: int, batch: int = 0, n_train: int = 4000, n_val: int = 1000, n_test: int = 1600,
             anomaly_frac: float = 0.08) -> Prepared:
    z = np.load(platform_dir(domain) / "prepared.npz")
    base_train, base_val = z["x_train"].astype(np.float64), z["x_val"].astype(np.float64)
    mu, sd = base_train.mean(0), base_train.std(0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    prof = site_profile(domain, seed)
    r = np.random.default_rng([seed, batch])

    def site(rows: np.ndarray) -> np.ndarray:     # standardized platform rows -> this site's standardized rows
        x = rows @ prof["mix"]
        x = x + prof["warp"] * np.tanh(x[:, prof["pairs"][:, 0]] * x[:, prof["pairs"][:, 1]])
        x = (x - x.mean(0)) / (x.std(0) + 1e-8)
        return x * prof["gain"] + prof["shift"] + r.normal(0, prof["noise"], rows.shape)

    def pick(src: np.ndarray, n: int) -> np.ndarray:
        return (src[r.integers(0, len(src), n)] - mu) / sd

    n_anom = int(round(n_test * anomaly_frac))
    tr = site(pick(base_train, n_train))
    va = site(pick(base_train, n_val))
    te_norm = site(pick(base_val, n_test - n_anom))
    an = site(pick(base_val, n_anom))
    dim = an.shape[1]
    cats = np.array([ANOMALY_TYPES[i % 4] for i in r.permutation(n_anom)])
    for i, c in enumerate(cats):
        k = max(2, int(dim * r.uniform(.06, .15)))
        idx = r.choice(dim, k, replace=False)
        if c == "spike":
            an[i, idx] += r.choice([-1, 1], k) * r.uniform(2.5, 5.0, k)
        elif c == "drift":
            d = r.normal(0, 1, dim)
            an[i] += d / np.linalg.norm(d) * np.sqrt(dim) * r.uniform(.45, .9)
        elif c == "stuck sensor":
            an[i, idx] = prof["shift"][idx] + r.choice([-1, 1]) * r.uniform(2.0, 3.5)
        else:
            an[i] += r.normal(0, r.uniform(.8, 1.4), dim)
    x_test = np.vstack([te_norm, an])
    y_test = np.r_[np.zeros(len(te_norm), int), np.ones(n_anom, int)]
    cat_test = np.r_[np.array(["normal"] * len(te_norm)), cats]
    o = r.permutation(len(x_test))
    back = lambda a: (a * sd + mu).astype(np.float32)
    return Prepared(x_train=back(tr), x_val=back(va), x_test=back(x_test[o]), y_test=y_test[o], cat_test=cat_test[o],
                    meta={"split": f"synthetic site (seed {seed}), batch {batch}: {n_train} train / {n_val} val normal rows, "
                                   f"{n_test} test rows with {n_anom} injected faults",
                          "test_labels": "injected fault patterns: " + ", ".join(ANOMALY_TYPES),
                          "synthetic": True, "batch": batch})
