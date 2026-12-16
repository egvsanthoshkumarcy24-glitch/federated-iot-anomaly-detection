"""Check that everything the demo needs is in place: Python packages, datasets, prepared data, base models, ports.

  python check_setup.py                 # all four domains
  python check_setup.py --domains industrial_pumps healthcare_ecg

Nothing is downloaded or changed: this only looks. Exit code 0 = the demo can start, 1 = something must be fixed.
Each problem comes with the command that fixes it. `python start_demo.py` runs those commands for you.

Where the datasets go (the folder is created by scripts/setup_data.py, or by you if you already have the files):

  data/raw/cold_chain/        <freezer>_temp.parquet (e.g. 806016_temp.parquet) + fault_summary_R1.xlsx
  data/raw/industrial_pumps/  SKAB CSVs named <folder>__<n>.csv (e.g. valve1__0.csv, anomaly-free__anomaly-free.csv)
  data/raw/iot_security/      N-BaIoT CSVs named <Device>__<traffic>.csv (e.g. Danmini_Doorbell__benign.csv)
                              or the original archive nbaiot.zip (extracted automatically)
  data/raw/healthcare_ecg/    MIT-BIH records <n>.dat / .hea / .atr (e.g. 100.dat) or the original mitdb.zip
"""
from __future__ import annotations

import argparse
import importlib
import json
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

OK, BAD, WARN = "OK  ", "FAIL", "WARN"
PACKAGES = [("torch", "torch"), ("numpy", "numpy"), ("pandas", "pandas"), ("pyarrow", "pyarrow"),
            ("openpyxl", "openpyxl"), ("scikit-learn", "sklearn"), ("scipy", "scipy"), ("matplotlib", "matplotlib"),
            ("wfdb", "wfdb"), ("fastapi", "fastapi"), ("python-multipart", "multipart"), ("uvicorn", "uvicorn"),
            ("httpx", "httpx"), ("pydantic", "pydantic")]
ARCHIVES = {"iot_security": "nbaiot.zip", "healthcare_ecg": "mitdb.zip"}


def line(status: str, what: str, fix: str = "") -> bool:
    print(f"  [{status}] {what}" + (f"\n         -> {fix}" if fix else ""))
    return status != BAD


def check_python() -> bool:
    print("Python and packages")
    ok = line(OK if sys.version_info >= (3, 10) else BAD, f"Python {sys.version.split()[0]}",
              "" if sys.version_info >= (3, 10) else "install Python 3.10 or newer")
    missing = []
    for pip_name, mod in PACKAGES:
        try:
            importlib.import_module(mod)
        except Exception:
            missing.append(pip_name)
    if missing:
        ok = line(BAD, "missing packages: " + ", ".join(missing),
                  "pip install torch --index-url https://download.pytorch.org/whl/cpu && "
                  "pip install -r requirements-platform.txt") and False
    else:
        line(OK, f"all {len(PACKAGES)} required packages import")
    return ok


def raw_status(domain: str) -> tuple[bool, list[str]]:
    """(complete, missing file names) for the raw files every owner of the domain needs."""
    from fedplatform.datasets import module, raw_dir
    from fedplatform.registry import DOMAINS
    mod, raw, spec = module(domain), raw_dir(domain), DOMAINS[domain]
    entities = spec["base"] + [e for c in spec["companies"].values() for e in c["entities"]]
    if domain in ARCHIVES and (raw / ARCHIVES[domain]).exists():
        return True, []
    missing = []
    for e in entities:
        files = mod.entity_files(raw, e)   # expected paths (glob-based for N-BaIoT)
        if domain == "iot_security":   # one CSV per traffic type: the benign one must be there
            if not (raw.exists() and any(raw.glob(f"{e}__benign*.csv"))):
                missing.append(f"{e}__benign.csv")
        elif files:
            missing += [f.name for f in files if not f.exists()]
        else:
            missing.append(e)
    missing += [f for f in mod.SHARED_FILES if not (raw / f).exists()]
    return not missing, missing


def _rel(p: Path) -> str:
    """Format a path relative to ROOT when possible, stripping any Windows \\\\?\\ prefix."""
    clean = Path(str(p).removeprefix("\\\\?\\"))
    try:
        return str(clean.relative_to(ROOT))
    except ValueError:
        return str(clean)


def check_domain(domain: str) -> dict:
    from fedplatform.datasets import company_dir, platform_dir, raw_dir
    from fedplatform.registry import DOMAINS
    spec = DOMAINS[domain]
    print(f"\n{spec['title']}  ({domain})")
    raw_ok, missing = raw_status(domain)
    raw_label = _rel(raw_dir(domain))
    if raw_ok:
        line(OK, f"raw dataset files in {raw_label}")
    else:
        shown = ", ".join(missing[:4]) + (f" and {len(missing) - 4} more" if len(missing) > 4 else "")
        line(WARN, f"raw files missing in {raw_label}: {shown}",
             f"copy them there, or download: python scripts/setup_data.py --domains {domain}")
    plat = (platform_dir(domain) / "prepared.npz").exists()
    line(OK if plat else WARN, "platform data prepared (host's base partition)" if plat else "platform data not prepared",
         "" if plat else f"python scripts/setup_data.py --domains {domain}" + ("" if raw_ok else "   (needs the raw files)"))
    comps = {cid: (company_dir(cid) / "company.json").exists() for cid in spec["companies"]}
    ready = [cid for cid, ok in comps.items() if ok]
    line(OK if len(ready) == len(comps) else WARN, f"company folders: {len(ready)} of {len(comps)} ready"
         + (f" (missing: {', '.join(c for c, ok in comps.items() if not ok)})" if len(ready) < len(comps) else ""),
         "" if len(ready) == len(comps) else f"python scripts/setup_data.py --domains {domain}")
    base = (ROOT / "models" / "base" / f"{domain}.npz").exists() and (ROOT / "models" / "base" / f"{domain}.json").exists()
    line(OK if base else WARN, "pre-trained base model in models/base" if base else "base model missing (the host would start from a random model)",
         "" if base else f"python scripts/train_base_models.py --domains {domain}   (needs the prepared platform data)")
    return {"domain": domain, "raw": raw_ok, "platform": plat, "companies": ready, "base": base,
            "demo_ready": plat and base, "can_prepare": raw_ok}


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) != 0


def check_ports(n_portals: int) -> bool:
    print("\nNetwork ports (this machine)")
    ports = {"live demo": [8000], "host console": [8100], "company portals": list(range(8201, 8201 + max(1, n_portals)))}
    ok = True
    for what, ps in ports.items():
        busy = [p for p in ps if not port_free(p)]
        ok = line(OK if not busy else BAD, f"{what}: port{'s' if len(ps) > 1 else ''} {ps[0]}{'-' + str(ps[-1]) if len(ps) > 1 else ''} free"
                  if not busy else f"{what}: port(s) {busy} already in use",
                  "" if not busy else "stop the program using them (an earlier demo still running?)") and ok
    return ok


def run_checks(domains: list[str], quiet_ports: bool = False) -> tuple[bool, list[dict]]:
    print("=" * 78 + "\nDemo setup check\n" + "=" * 78)
    py_ok = check_python()
    if not py_ok:
        print("\nInstall the packages first; the dataset checks need them.")
        return False, []
    from fedplatform.registry import DOMAINS
    unknown = [d for d in domains if d not in DOMAINS]
    if unknown:
        raise SystemExit(f"unknown domain(s) {unknown}; choose from {list(DOMAINS)}")
    results = [check_domain(d) for d in domains]
    n_portals = sum(len(r["companies"]) for r in results) + 2 * sum(r["platform"] for r in results)
    ports_ok = True if quiet_ports else check_ports(n_portals)
    ready = [r["domain"] for r in results if r["demo_ready"]]
    print("\n" + "=" * 78)
    if ready and ports_ok:
        print(f"READY: the demo can start with {len(ready)} domain(s): {', '.join(ready)}")
        rest = [r["domain"] for r in results if not r["demo_ready"]]
        if rest:
            print(f"       not ready (shown above how to fix): {', '.join(rest)}")
        print("       start it with:  python start_demo.py")
    else:
        print("NOT READY: fix the FAIL / WARN lines above (or run `python start_demo.py`, which prepares what it can).")
    print("=" * 78)
    return bool(ready) and ports_ok, results


def main():
    from fedplatform.registry import DOMAINS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--domains", nargs="*", default=list(DOMAINS))
    ap.add_argument("--json", action="store_true", help="also print the result as JSON")
    a = ap.parse_args()
    ok, results = run_checks(a.domains)
    if a.json:
        print(json.dumps(results, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
