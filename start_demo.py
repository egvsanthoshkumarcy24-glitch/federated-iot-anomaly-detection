"""One command to prepare everything and start the demo.

  python start_demo.py                     # use the datasets already in data/ (nothing is downloaded)
  python start_demo.py --download          # also download datasets that are missing (several GB in total)
  python start_demo.py --domains industrial_pumps healthcare_ecg
  python start_demo.py --fresh             # forget earlier rounds / passwords and start the federation at round 0
  python start_demo.py --install           # pip-install the required packages first

What it does, in order (each step is skipped when its result already exists):
  1. checks Python and the required packages                       (check_setup.py)
  2. prepares each domain whose raw files are present               (scripts/setup_data.py)
  3. trains a base model only for a domain that has none            (scripts/train_base_models.py; shipped in models/base)
  4. creates the synthetic demo sites                                (scripts/make_synthetic.py)
  5. writes upload-ready CSVs for the live demo from the IoT data   (data/live_demo_samples/company_A|B|C.csv)
  6. starts the live demo         http://127.0.0.1:8000             (demo_app.py)
     and the federation demo      http://127.0.0.1:8100 (host) + one portal per company from :8201
                                                                     (scripts/run_demo.py, with --warm warm-up rounds)
Passwords are printed and saved in data/demo_credentials.json. Press Ctrl-C once to stop everything.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
sys.path.insert(0, str(ROOT))


def step(title: str) -> None:
    print("\n" + "-" * 78 + f"\n{title}\n" + "-" * 78, flush=True)


def run(args: list[str], what: str) -> bool:
    print(f"$ python {' '.join(args)}", flush=True)
    r = subprocess.run([PY, *args], cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)})
    if r.returncode != 0:
        print(f"!! {what} failed (exit code {r.returncode}); continuing without it", flush=True)
    return r.returncode == 0


def install() -> None:
    step("Installing the required packages")
    subprocess.run([PY, "-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cpu"], check=False)
    subprocess.run([PY, "-m", "pip", "install", "-r", str(ROOT / "requirements-platform.txt")], check=True)


def live_demo_samples() -> list[Path]:
    """Three upload files for the live demo (115 N-BaIoT features + label), one IoT device each, from data/raw."""
    import numpy as np
    import pandas as pd
    from fedplatform.datasets import raw_dir
    out = ROOT / "data" / "live_demo_samples"
    files = [out / f"company_{c}.csv" for c in "ABC"]
    if all(f.exists() for f in files):
        return files
    raw = raw_dir("iot_security")
    devices = ["Danmini_Doorbell", "Ecobee_Thermostat", "Philips_B120N10_Baby_Monitor"]
    if not raw.exists() or not all(any(raw.glob(f"{d}__benign*.csv")) for d in devices):
        return []
    out.mkdir(parents=True, exist_ok=True)
    for k, (dev, f) in enumerate(zip(devices, files)):
        rng = np.random.default_rng(42 + k)
        benign = pd.read_csv(next(raw.glob(f"{dev}__benign*.csv")), nrows=20000)
        benign = benign.sample(min(2250, len(benign)), random_state=42 + k).assign(label=0, attack_category="benign")
        attacks = []
        for a in sorted(p for p in raw.glob(f"{dev}__*.csv") if "benign" not in p.name):
            df = pd.read_csv(a, nrows=5000)
            name = a.stem.split("__", 1)[1]
            attacks.append(df.sample(min(len(df), 120), random_state=int(rng.integers(1 << 30))).assign(label=1, attack_category=name))
        attack = pd.concat(attacks).sample(frac=1, random_state=42 + k).head(750) if attacks else benign.iloc[:0]
        pd.concat([benign, attack]).sample(frac=1, random_state=k).to_csv(f, index=False)
    return files


def wait_http(url: str, seconds: int = 120) -> bool:
    import httpx
    for _ in range(seconds * 2):
        try:
            httpx.get(url, timeout=1)
            return True
        except Exception:
            time.sleep(0.5)
    return False


def _stop_on_signals() -> None:
    """Ctrl-C and `kill` both stop the demo cleanly (also when started from a script that ignores Ctrl-C)."""
    import signal

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, stop)


def main():
    _stop_on_signals()
    ap = argparse.ArgumentParser(description="Prepare everything and start the demo")
    ap.add_argument("--domains", nargs="*", default=None, help="default: every domain")
    ap.add_argument("--download", action="store_true", help="download datasets that are missing")
    ap.add_argument("--fresh", action="store_true", help="reset the federation (round 0, new passwords)")
    ap.add_argument("--warm", type=int, default=1, help="federation rounds to run before handing over (default 1)")
    ap.add_argument("--no-synthetic", action="store_true", help="real-data companies only")
    ap.add_argument("--no-live-demo", action="store_true", help="do not start the live demo on :8000")
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    ap.add_argument("--install", action="store_true", help="pip-install the required packages first")
    a = ap.parse_args()

    if a.install:
        install()
    import check_setup
    from fedplatform.registry import DOMAINS
    domains = a.domains or list(DOMAINS)

    step("1. Checking Python, packages and datasets")
    if not check_setup.check_python():
        raise SystemExit("\nMissing packages: run  python start_demo.py --install  (or the pip command above).")
    states = {}
    for d in domains:
        states[d] = check_setup.check_domain(d)

    step("2-3. Preparing data and base models")
    for d in domains:
        s = states[d]
        needs_data = not s["platform"] or len(s["companies"]) < len(DOMAINS[d]["companies"])
        if needs_data and (s["can_prepare"] or a.download):
            run(["scripts/setup_data.py", "--domains", d], f"preparing {d}")
        elif needs_data:
            print(f"[{d}] raw files not found and --download not given: skipping this domain's preparation")
        s = states[d] = check_setup.check_domain(d) if needs_data else s
        if s["platform"] and not s["base"]:
            print(f"[{d}] no base model: training one (this can take a while)")
            run(["scripts/train_base_models.py", "--domains", d, "--fed-rounds", "0"], f"training the {d} base model")
            s = states[d] = check_setup.check_domain(d)
    ready = [d for d in domains if states[d]["demo_ready"]]
    if not ready:
        raise SystemExit("\nNo domain is ready: put the datasets in data/raw/<domain>/ (see check_setup.py) "
                         "or run  python start_demo.py --download")
    skipped = [d for d in domains if d not in ready]
    print(f"\nready: {', '.join(ready)}" + (f"   (skipped: {', '.join(skipped)})" if skipped else ""))

    if not a.no_synthetic:
        step("4. Synthetic demo sites")
        run(["scripts/make_synthetic.py", "--domains", *ready], "creating synthetic demo sites")

    procs: list[subprocess.Popen] = []
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    try:
        if not a.no_live_demo:
            step("5-6. Live demo (single-server simulation) on http://127.0.0.1:8000")
            samples = live_demo_samples()
            if samples:
                print("upload these files as Company A, B and C:")
                for f in samples:
                    print(f"   {f}")
            else:
                print("no IoT data for upload samples: the live demo accepts any CSV with 115 numeric feature "
                      "columns and a 0/1 'label' column")
            if check_setup.port_free(8000):
                procs.append(subprocess.Popen([PY, "-m", "uvicorn", "demo_app:app", "--host", "127.0.0.1", "--port", "8000",
                                               "--log-level", "warning"], cwd=ROOT, env=env))
            else:
                print("!! port 8000 is in use: the live demo is not started")

        step("6. Federation demo: host + company portals" + (f" + {a.warm} warm-up round(s)" if a.warm else ""))
        cmd = [PY, "-u", "scripts/run_demo.py", "--domains", *ready, "--warm", str(a.warm)]
        if a.fresh:
            cmd.append("--reset")
        if a.no_synthetic:
            cmd.append("--no-synthetic")
        demo = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        procs.append(demo)
        opened = False
        for out in demo.stdout:
            print(out, end="", flush=True)
            if not opened and "Ctrl-C stops everything" in out:
                opened = True
                print("\nDEMO READY")
                print("  live demo         http://127.0.0.1:8000" if not a.no_live_demo else "", flush=True)
                print("  federation host   http://127.0.0.1:8100   (password above)", flush=True)
                print("Press Ctrl-C to stop everything.", flush=True)
                if not a.no_browser:
                    if not a.no_live_demo and wait_http("http://127.0.0.1:8000/api/status", 20):
                        webbrowser.open("http://127.0.0.1:8000")
                    webbrowser.open("http://127.0.0.1:8100")
        demo.wait()
        if demo.returncode not in (0, None) and not opened:
            raise SystemExit(f"the federation demo stopped (exit code {demo.returncode}); see the messages above")
    except KeyboardInterrupt:
        print("\nstopping ...")
    finally:
        import signal
        for p in procs:   # ask politely first: run_demo.py then stops the host and every company portal it started
            if p.poll() is None:
                p.send_signal(signal.SIGINT) if os.name != "nt" else p.terminate()
        for p in procs:
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
        print("stopped.", flush=True)


if __name__ == "__main__":
    main()
