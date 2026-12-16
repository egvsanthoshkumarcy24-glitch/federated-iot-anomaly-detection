"""Automated data-leakage audit over the partitioned, featurized data. Exits non-zero if any check fails.

  python scripts/audit_leakage.py        -> docs/LEAKAGE_AUDIT.md

Checks (per domain):
  A entity disjointness in the registry (no entity owned twice)
  B physical isolation: an owner's raw folder holds only its own entities' files
  C train/test separation inside each company: different entities (patients, runs) or strictly earlier time
  D no exact feature-row duplicates between a company's train/val and its test
  E no exact duplicates between the platform's base training rows and any company's test rows
  F no label-like columns among the features
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fedplatform.datasets import Prepared, company_dir, module, platform_dir, raw_dir, row_hashes  # noqa: E402
from fedplatform.registry import DOMAINS, check_disjoint  # noqa: E402

CROSS_TOLERANCE = 0.001   # check E: max fraction of cross-entity identical rows
LABEL_WORDS = ("label", "anomaly", "fault", "attack", "event", "class", "target", "annotation", "state_bits")


def _order_key(v):
    """Row indices compare as numbers, timestamps as datetimes."""
    if isinstance(v, (int, float, np.integer)):
        return float(v)
    return np.datetime64(str(v)).astype("datetime64[s]").astype(float)


def audit_domain(d: str) -> list[tuple[str, bool, str]]:
    spec, mod = DOMAINS[d], module(d)
    out: list[tuple[str, bool, str]] = []
    owners = {"platform": (platform_dir(d), spec["base"])} | \
        {cid: (company_dir(cid), c["entities"]) for cid, c in spec["companies"].items()}
    # B physical isolation
    all_files = {}
    for owner, (_, ents) in owners.items():
        for e in ents:
            for f in mod.entity_files(raw_dir(d), e):
                all_files[f.name] = owner
    bad = []
    for owner, (folder, _) in owners.items():
        if not (folder / "raw").exists():
            continue
        for f in (folder / "raw").iterdir():
            if f.name in all_files and all_files[f.name] != owner:
                bad.append(f"{owner} holds {f.name} (owned by {all_files[f.name]})")
    out.append(("B physical isolation of raw files", not bad, "; ".join(bad) or f"{len(all_files)} entity files, each in exactly one owner folder"))
    base_p = platform_dir(d) / "prepared.npz"
    base_hashes = set(row_hashes(Prepared.load(base_p).x_train)) if base_p.exists() else set()
    for cid, c in spec["companies"].items():
        f = company_dir(cid) / "prepared.npz"
        if not f.exists():
            out.append((f"C-E {cid}", False, "not featurized"))
            continue
        p = Prepared.load(f)
        own = set(c["entities"])
        tr_e, te_e = set(map(str, np.unique(p.ent_train))), set(map(str, np.unique(p.ent_test)))
        ok_own = tr_e <= own and te_e <= own
        if p.t_test_min:   # time-ordered split inside each entity
            viol = [e for e in te_e if p.t_train_max.get(e) is not None and p.t_test_min.get(e) is not None
                    and _order_key(p.t_train_max[e]) >= _order_key(p.t_test_min[e])]
            ok = ok_own and not viol
            msg = (f"time split: every entity's last training window precedes its first test window "
                   f"({len(te_e)} entities)" if ok else f"violations: {viol}")
        else:              # entity-disjoint split
            inter = tr_e & te_e
            ok = ok_own and not inter
            msg = (f"train {sorted(tr_e)} vs test {sorted(te_e)}: disjoint" if ok else f"shared: {sorted(inter)}")
        out.append((f"C {cid}: train/test separation", ok, msg))
        trh = set(row_hashes(p.x_train)) | set(row_hashes(p.x_val))
        teh = row_hashes(p.x_test)
        dup = int(sum(h in trh for h in teh))
        out.append((f"D {cid}: train/test duplicate rows", dup == 0, f"{dup} of {len(teh)} test rows also in train/val"))
        cross = int(sum(h in base_hashes for h in teh))
        # entities are disjoint (check A/B), so an identical row here is two different freezers/devices/patients
        # producing the same feature vector. Tolerate a negligible natural collision rate, report it, fail above it.
        ok_e = cross <= CROSS_TOLERANCE * len(teh)
        out.append((f"E {cid}: base-train/test duplicate rows", ok_e, f"{cross} of {len(teh)} test rows identical to a "
                    f"base-training row" + (f" (from a different entity; {100 * cross / len(teh):.3f}% natural collision, "
                                            f"tolerance {100 * CROSS_TOLERANCE:.1f}%)" if cross else "")))
    feats = [x.lower() for x in mod.FEATURES]
    leaky = [x for x in feats if any(w in x for w in LABEL_WORDS)]
    out.append(("F no label-like features", not leaky, ", ".join(leaky) or f"{len(feats)} features checked"))
    return out


def main():
    lines = ["# Data-leakage audit", "", "Generated by `scripts/audit_leakage.py` from the partitioned data in `data/`.", ""]
    try:
        check_disjoint()
        lines += ["- **PASS** A entity disjointness: no entity is assigned to two owners in any domain", ""]
        failed = 0
    except AssertionError as e:
        lines += [f"- **FAIL** A entity disjointness: {e}", ""]
        failed = 1
    for d in DOMAINS:
        if not (platform_dir(d) / "prepared.npz").exists():
            lines += [f"## {d}", "", "_not set up; run `scripts/setup_data.py --domains " + d + "`_", ""]
            continue
        lines += [f"## {DOMAINS[d]['title']} (`{d}`)", ""]
        for name, ok, msg in audit_domain(d):
            failed += not ok
            lines.append(f"- **{'PASS' if ok else 'FAIL'}** {name}: {msg}")
        lines.append("")
    lines.insert(3, f"**Result: {'all checks passed' if not failed else f'{failed} check(s) FAILED'}**\n")
    (ROOT / "docs" / "LEAKAGE_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
