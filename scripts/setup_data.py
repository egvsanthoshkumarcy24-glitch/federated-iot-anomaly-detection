"""Download the real datasets and partition them into the platform's base data and each company's private data.

  python scripts/setup_data.py                      # all domains
  python scripts/setup_data.py --domains healthcare_ecg industrial_pumps
  python scripts/setup_data.py --skip-download      # re-partition / re-featurize only

Result:
  data/platform/<domain>/raw/       + prepared.npz   (host: pre-trains the base model from this)
  data/companies/<company>/raw/     + prepared.npz   (company: only its own app reads this)
Files are hard-linked from data/raw when possible (no extra disk), copied otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fedplatform.datasets import company_dir, module, platform_dir, raw_dir  # noqa: E402
from fedplatform.registry import DOMAINS, check_disjoint  # noqa: E402


def place(src: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    if dst.exists():
        return
    if not src.exists():
        raise FileNotFoundError(src)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def setup_domain(domain: str, download: bool, featurize_companies: bool) -> dict:
    spec, mod, raw = DOMAINS[domain], module(domain), raw_dir(domain)
    entities = spec["base"] + [e for c in spec["companies"].values() for e in c["entities"]]
    if download:
        t = time.time()
        print(f"[{domain}] downloading ...", flush=True)
        mod.download(raw, entities)
        print(f"[{domain}] download done in {time.time() - t:.0f}s", flush=True)
    owners = [("platform", platform_dir(domain), spec["base"], None)] + \
        [(cid, company_dir(cid), c["entities"], c.get("test_entities")) for cid, c in spec["companies"].items()]
    report = {}
    for owner, folder, ents, test_ents in owners:
        for e in ents:
            for f in mod.entity_files(raw, e):
                place(f, folder / "raw")
        for f in mod.SHARED_FILES:
            place(raw / f, folder / "raw")
        role = "base" if owner == "platform" else "company"
        if role == "company":
            (folder / "company.json").write_text(json.dumps(
                {"company_id": owner, "name": spec["companies"][owner]["name"], "domain": domain,
                 "entities": ents, "test_entities": test_ents}, indent=1))
            if not featurize_companies:
                continue
        t = time.time()
        p = mod.featurize(folder / "raw", ents, role, test_ents)
        p.meta["role"], p.meta["domain"] = role, domain
        p.save(folder / "prepared.npz")
        report[owner] = p.summary()
        print(f"[{domain}] {owner:18s} featurized in {time.time() - t:.0f}s: "
              f"train {len(p.x_train)}, val {len(p.x_val)}"
              + (f", test {len(p.y_test)} ({int(p.y_test.sum())} anomalous)" if p.y_test is not None else ""), flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="*", default=list(DOMAINS))
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--no-company-featurize", action="store_true",
                    help="leave company featurization to each company app")
    a = ap.parse_args()
    check_disjoint()
    out = {}
    for d in a.domains:
        out[d] = setup_domain(d, not a.skip_download, not a.no_company_featurize)
    (ROOT / "data" / "setup_report.json").write_text(json.dumps(out, indent=1, default=str))
    print("done ->", ROOT / "data" / "setup_report.json")


if __name__ == "__main__":
    main()
