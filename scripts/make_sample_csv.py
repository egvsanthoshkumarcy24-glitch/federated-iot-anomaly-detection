"""Write a SYNTHETIC raw sensor CSV (one row per sample, vendor-style column names) to try the company app.

  python scripts/make_sample_csv.py cold_chain 1 sample_coldchain.csv
Columns are deliberately NOT named like the platform's channels so the mapping step is exercised.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedplatform.domains import DOMAIN_CHANNELS, WINDOW, generate  # noqa: E402

VENDOR = {"cold_chain": ["Temp (C)", "RH %", "Door", "Comp kW", "Vib g", "Ambient"],
          "manufacturing": ["Current A", "Vibration", "SpindleTemp", "Pressure bar", "RPM", "Power kW"]}

if __name__ == "__main__":
    domain, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    w, y, _ = generate(domain, 900, 150, seed, return_windows=True)
    n, T, C = w.shape
    df = pd.DataFrame(w.reshape(n * T, C), columns=VENDOR[domain])
    df.insert(0, "timestamp", pd.date_range("2026-01-01", periods=n * T, freq="10s"))
    df["is_anomaly"] = np.repeat(y, WINDOW)
    df.to_csv(out, index=False)
    print(f"wrote {out}: {len(df)} rows, {n} windows, {int(y.sum())} anomalous (SYNTHETIC)")
