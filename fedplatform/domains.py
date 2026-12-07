"""Domain schemas ("cohorts") and SYNTHETIC sensor-window generators.

All generated data is synthetic and exists only to exercise the platform. It is NOT real
cold-chain or factory telemetry and says nothing about real-world detection accuracy.

A window of T sensor samples over C channels is summarised into C x 6 statistics
(mean, std, min, max, slope, mean-abs-diff). Companies in the same domain share a schema
and therefore a cohort model. The "universal" cohort maps any domain's channels onto
anonymous slots so heterogeneous companies *can* be forced into one model (we measure the cost).
"""
from __future__ import annotations

import numpy as np

STATS = ["mean", "std", "min", "max", "slope", "mad"]
WINDOW = 60
SEV_LO, SEV_HI = 0.02, 0.35  # anomaly severity range (kept mild so the task is non-trivial)

DOMAIN_CHANNELS = {
    "cold_chain": ["temp_c", "humidity", "door_open", "compressor_kw", "vibration", "ambient_c"],
    "manufacturing": ["motor_current", "vibration", "spindle_temp", "pressure", "rpm", "power_kw"],
}
ANOMALIES = {
    "cold_chain": ["compressor_fail", "door_ajar", "sensor_flatline", "power_surge"],
    "manufacturing": ["bearing_wear", "overheat", "pressure_leak", "stuck_sensor"],
}


def feature_names(channels: list[str]) -> list[str]:
    return [f"{c}__{s}" for c in channels for s in STATS]


# cohort id -> feature names. "universal" = anonymous channel slots (any 6-channel domain fits).
COHORT_SCHEMAS: dict[str, list[str]] = {
    "cold_chain": feature_names(DOMAIN_CHANNELS["cold_chain"]),
    "manufacturing": feature_names(DOMAIN_CHANNELS["manufacturing"]),
    "universal": feature_names([f"slot{i}" for i in range(6)]),
    "iot_nbaiot": [f"f{i}" for i in range(115)],  # N-BaIoT 115-feature vectors (existing notebooks)
}


def summarise(windows: np.ndarray) -> np.ndarray:
    """(n, T, C) -> (n, C*6) window statistics."""
    n, T, C = windows.shape
    t = np.arange(T, dtype=np.float64)
    t = (t - t.mean()) / t.std()
    mean = windows.mean(1)
    std = windows.std(1)
    mn, mx = windows.min(1), windows.max(1)
    slope = (windows * t[None, :, None]).mean(1) / (t * t).mean()
    mad = np.abs(np.diff(windows, axis=1)).mean(1)
    stack = np.stack([mean, std, mn, mx, slope, mad], axis=2)  # (n, C, 6)
    return stack.reshape(n, C * 6)


def _cold_chain(n, rng, setpoint, kind):
    T = WINDOW
    t = np.arange(T)[None, :].repeat(n, 0).astype(float)
    period = rng.uniform(14, 26, (n, 1))
    phase = rng.uniform(0, 2 * np.pi, (n, 1))
    wave = np.sin(2 * np.pi * t / period + phase)
    on = (wave < 0).astype(float)  # compressor runs when it is warm-ish
    door = (rng.random((n, T)) < 0.02).astype(float)
    temp = setpoint + 0.8 * wave + 0.35 * door + rng.normal(0, 0.15, (n, T))
    hum = 55 + 6 * door + rng.normal(0, 1.5, (n, T))
    kw = 1.8 * on + rng.normal(0, 0.08, (n, T))
    vib = 0.2 + 0.1 * on + rng.normal(0, 0.02, (n, T))
    amb = 24 + 3 * np.sin(2 * np.pi * t / 400 + phase) + rng.normal(0, 0.3, (n, T))
    if kind is not None:
        sev = rng.uniform(SEV_LO, SEV_HI, (n, 1))  # severity: many anomalies are mild
        s = rng.integers(10, 30, (n, 1))
        after = (t >= s).astype(float)
        ramp = np.clip(t - s, 0, None) * sev
        if kind == "compressor_fail":
            kw = kw * (1 - after * sev) + 0.05 * after * sev
            temp = temp + 0.15 * ramp
        elif kind == "door_ajar":
            door = np.maximum(door, after * (rng.random((n, 1)) < sev))
            temp = temp + 0.08 * ramp
            hum = hum + 15 * after * sev
        elif kind == "sensor_flatline":
            s2 = (55 - (sev * 40)).astype(int)  # milder = flatlines only near the end of the window
            fl = (t >= s2).astype(float)
            temp = np.where(fl > 0, np.take_along_axis(temp, s2, 1), temp)
            hum = np.where(fl > 0, np.take_along_axis(hum, s2, 1), hum)
        elif kind == "power_surge":
            kw = kw + after * sev * (2.5 * on + rng.normal(0, 0.5, (n, T)))
            vib = vib + after * sev * (0.4 + rng.normal(0, 0.1, (n, T)))
    return np.stack([temp, hum, door, kw, vib, amb], axis=2)


def _manufacturing(n, rng, rpm_target, kind):
    T = WINDOW
    t = np.arange(T)[None, :].repeat(n, 0).astype(float)
    phase = rng.uniform(0, 2 * np.pi, (n, 1))
    load = 0.6 + 0.1 * np.sin(2 * np.pi * t / 120 + phase) + rng.normal(0, 0.02, (n, T))
    rpm = rpm_target + rng.normal(0, 5, (n, T))
    cur = 10 * load + rng.normal(0, 0.3, (n, T))
    vib = 0.5 + rng.normal(0, 0.05, (n, T))
    temp = 55 + 10 * (1 - np.exp(-t / 20)) + rng.normal(0, 0.4, (n, T))
    pres = 6.0 + rng.normal(0, 0.05, (n, T))
    pw = 5 * load + rng.normal(0, 0.15, (n, T))
    if kind is not None:
        sev = rng.uniform(SEV_LO, SEV_HI, (n, 1))
        s = rng.integers(10, 30, (n, 1))
        after = (t >= s).astype(float)
        ramp = np.clip(t - s, 0, None) * sev
        if kind == "bearing_wear":
            vib = vib * (1 + 0.8 * after * sev) + after * sev * rng.normal(0, 0.15, (n, T))
            cur = cur * (1 + 0.15 * after * sev)
        elif kind == "overheat":
            temp = temp + 0.4 * ramp
        elif kind == "pressure_leak":
            pres = pres - 0.03 * ramp
        elif kind == "stuck_sensor":
            s2 = (55 - (sev * 40)).astype(int)
            fl = (t >= s2).astype(float)
            rpm = np.where(fl > 0, np.take_along_axis(rpm, s2, 1), rpm)
            cur = np.where(fl > 0, np.take_along_axis(cur, s2, 1), cur)
    return np.stack([cur, vib, temp, pres, rpm, pw], axis=2)


def generate(domain: str, n_normal: int, n_anomaly: int, company_seed: int,
             data_seed: int = 0, return_windows: bool = False):
    """SYNTHETIC labelled windows for one company. Returns (x[n, 36], y, category[n]).

    `company_seed` fixes the company's own sensor calibration / operating point (the non-IID
    part: different gains, offsets, setpoints, noise). `data_seed` varies the sampled windows.
    """
    prof = np.random.default_rng(1000 + company_seed)
    gain = prof.uniform(0.85, 1.25, 6)
    offset = prof.normal(0, 0.5, 6)
    noise_mult = prof.uniform(0.9, 1.3)
    if domain == "cold_chain":
        level = prof.choice([4.0, 8.0, -18.0, 2.0])
        gen, kinds = (lambda n, r, k: _cold_chain(n, r, level, k)), ANOMALIES[domain]
    elif domain == "manufacturing":
        level = prof.choice([1500.0, 3000.0, 1800.0])
        gen, kinds = (lambda n, r, k: _manufacturing(n, r, level, k)), ANOMALIES[domain]
    else:
        raise ValueError(f"unknown domain {domain}")
    rng = np.random.default_rng(7919 * (company_seed + 1) + data_seed)
    parts, cats = [gen(n_normal, rng, None)], ["benign"] * n_normal
    per = max(1, n_anomaly // len(kinds)) if n_anomaly else 0
    for k in kinds[: len(kinds)]:
        if per:
            parts.append(gen(per, rng, k))
            cats += [k] * per
    w = np.concatenate(parts, 0)
    mu = w.mean(axis=(0, 1), keepdims=True)
    w = mu + (w - mu) * noise_mult  # company-specific noise level
    w = w * gain[None, None, :] + offset[None, None, :]
    y = np.array([0 if c == "benign" else 1 for c in cats], dtype=np.int64)
    perm = rng.permutation(len(y))
    if return_windows:  # raw (n, T, C) sensor windows, for exporting a realistic raw CSV
        return w[perm], y[perm], np.array(cats)[perm]
    x = summarise(w)
    return x[perm].astype(np.float32), y[perm], np.array(cats)[perm]
