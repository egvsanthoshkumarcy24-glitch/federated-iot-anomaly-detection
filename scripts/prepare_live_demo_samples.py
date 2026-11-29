"""Create bounded A/B/C classroom upload samples without modifying original raw or processed data."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "extracted"
OUT = ROOT / "experiments" / "live_demo_samples"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42


def sample(path: Path, n: int, category: str, seed: int) -> pd.DataFrame:
    df = pd.read_csv(path, nrows=10000)
    rng = np.random.default_rng(seed)
    if len(df) > n:
        df = df.iloc[rng.choice(len(df), size=n, replace=False)]
    df = df.reset_index(drop=True)
    df["label"] = 0 if category == "benign" else 1
    df["attack_category"] = category
    return df


def prepare(company: str, device: int) -> dict:
    benign = sample(RAW / f"{device}.benign.csv", 3000, "benign", SEED + device)
    attacks = []
    for offset, category in enumerate(("gafgyt_combo", "mirai_udp")):
        filename_category = category.replace("_", ".")
        attacks.append(sample(RAW / f"{device}.{filename_category}.csv", 500,
                             category, SEED + device + offset))
    attack = pd.concat(attacks, ignore_index=True)
    combined = pd.concat([benign, attack], ignore_index=True)
    combined = combined.iloc[np.random.default_rng(SEED).permutation(len(combined))].reset_index(drop=True)
    path = OUT / f"company_{company.lower()}_demo.csv"
    combined.to_csv(path, index=False)
    return {"company": company, "device": device, "path": str(path), "rows": len(combined),
            "benign": int((combined["label"] == 0).sum()),
            "attack": int((combined["label"] == 1).sum())}


def main():
    manifest = {company: prepare(company, device) for company, device in (("A", 1), ("B", 8), ("C", 2))}
    (OUT / "manifest.json").write_text(__import__("json").dumps(manifest, indent=2), encoding="utf-8")
    print(__import__("json").dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
