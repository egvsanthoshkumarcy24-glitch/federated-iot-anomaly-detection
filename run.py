"""Quick start: shows which datasets are available, then runs the project.

  python run.py                # dataset status, then start (asks before downloading anything)
  python run.py --check        # dataset status only
  python run.py --download     # download whatever is missing without asking, then start
  python run.py --domains industrial_pumps healthcare_ecg

One role per terminal (scripts/run_role.py):
  python run.py admin                  # terminal 1: the platform owner's host
  python run.py company st-marys       # terminal 2: one company's portal

Any other option (--fresh, --warm 0, --no-browser, --install ...) is passed on to start_demo.py, which does the work.
For a detailed report with a fix for every problem, use check_setup.py.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import check_setup  # noqa: E402

# approximate download sizes, from docs/DATASETS.md
SIZES = {"cold_chain": "1 GB", "industrial_pumps": "3 MB", "iot_security": "1.8 GB", "healthcare_ecg": "77 MB"}
SMALL = ["industrial_pumps", "healthcare_ecg"]


def missing_packages() -> list[str]:
    return [name for name, mod in check_setup.PACKAGES if importlib.util.find_spec(mod) is None]


def switch_to_venv() -> None:
    """If this Python lacks packages but the project has a virtual environment, continue in that one."""
    if os.environ.get("FED_RUN_IN_VENV"):
        return
    for venv in (".venv", ".venv311"):
        for exe in ("Scripts/python.exe", "bin/python"):
            py = ROOT / venv / exe
            if py.exists():
                print(f"(using the project's Python environment: {venv})", flush=True)
                child = subprocess.Popen([str(py), str(ROOT / "run.py"), *sys.argv[1:]],
                                         env={**os.environ, "FED_RUN_IN_VENV": "1"})
                while True:
                    try:
                        sys.exit(child.wait())
                    except KeyboardInterrupt:
                        pass   # the child gets Ctrl-C too; wait until it has stopped everything


def dataset_state(domain: str) -> str:
    """ready: prepared for the demo | downloaded: raw files here, start_demo.py prepares them | missing"""
    from fedplatform.datasets import company_dir, platform_dir
    from fedplatform.registry import DOMAINS
    if (platform_dir(domain) / "prepared.npz").exists() and all(
            (company_dir(c) / "company.json").exists() for c in DOMAINS[domain]["companies"]):
        return "ready"
    return "downloaded" if check_setup.raw_status(domain)[0] else "missing"


def show_datasets(domains: list[str]) -> dict[str, str]:
    from fedplatform.registry import DOMAINS
    states = {d: dataset_state(d) for d in domains}
    text = {"ready": "[OK] available", "downloaded": "[OK] available (will be prepared on start)"}
    print("\nDatasets")
    for d, s in states.items():
        print(f"  {d:18s} {DOMAINS[d]['title']:36s} " + text.get(s, f"[--] NOT available (~{SIZES[d]} download)"))
    print(f"\n{sum(s != 'missing' for s in states.values())} of {len(states)} datasets available.", flush=True)
    return states


def ask_download(missing: list[str]) -> list[str]:
    """Domains the user agrees to download; empty = none."""
    small = [d for d in missing if d in SMALL]
    options = [small] if small and small != missing else []
    options.append(missing)
    print("\nNo dataset is available yet, so there is nothing to run. Download now?")
    for i, ds in enumerate(options, 1):
        print(f"  {i}) " + ", ".join(f"{d} (~{SIZES[d]})" for d in ds))
    print("  Enter) quit")
    try:
        answer = input("> ").strip()
    except EOFError:
        answer = ""
    return options[int(answer) - 1] if answer in [str(i) for i in range(1, len(options) + 1)] else []


def run_role() -> None:
    if missing_packages():
        switch_to_venv()
        raise SystemExit("Missing Python packages. Install them with:  python run.py --install")
    from scripts import run_role as role
    role.main()


def main() -> None:
    if sys.argv[1:2] and sys.argv[1] in ("admin", "company"):
        return run_role()
    from fedplatform.registry import DOMAINS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--check", action="store_true", help="only show the dataset status")
    ap.add_argument("--download", action="store_true", help="download missing datasets without asking")
    ap.add_argument("--domains", nargs="+", choices=list(DOMAINS), default=list(DOMAINS), metavar="DOMAIN",
                    help="any of: " + ", ".join(DOMAINS))
    a, extra = ap.parse_known_args()

    lacking = missing_packages()
    if lacking:
        switch_to_venv()   # does not return if the project has an environment
        print("Missing Python packages: " + ", ".join(lacking))
        if "--install" not in extra:
            raise SystemExit("Install them and start with:  python run.py --install")
        import start_demo
        start_demo.install()
        extra.remove("--install")
        importlib.invalidate_caches()

    states = show_datasets(a.domains)
    missing = [d for d, s in states.items() if s == "missing"]
    if a.check:
        sys.exit(1 if missing else 0)

    run = a.domains if a.download else [d for d in a.domains if d not in missing]
    download = a.download
    if not run:
        run = ask_download(missing)
        download = True
        if not run:
            raise SystemExit("Nothing started. Later:  python run.py --download --domains " +
                             " ".join([d for d in missing if d in SMALL] or missing))
    elif missing and not download:
        print("Starting without: " + ", ".join(missing) + "   (add them with: python run.py --download)")
    if not check_setup.port_free(8100):
        raise SystemExit("Port 8100 is already in use: is the project already running? Stop it first (Ctrl-C).")

    import start_demo
    sys.argv = ["start_demo.py", "--domains", *run, *(["--download"] if download else []), *extra]
    start_demo.main()


if __name__ == "__main__":
    main()
