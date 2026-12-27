"""Run ONE role per terminal, like the real thing: the platform owner in one window, each company in its own.

  terminal 1:  python run.py admin                       # the host; creates the accounts and prints them
  terminal 2:  python run.py company st-marys            # one company's portal, with only that company's data
  terminal 3:  python run.py company cityheart

Everybody signs in at http://127.0.0.1:8100: the account decides which dashboard opens.

Two laptops: start `python run.py admin --lan` on the first; copy ONE company folder (data/companies/<id>) and the
code to the second and run `python run.py company <id> --server http://<first laptop's IP>:8100` there, then sign in on
the address that prints. Plain HTTP: use this on a network you trust.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fedplatform.datasets import company_dir  # noqa: E402
from fedplatform.registry import DOMAINS  # noqa: E402
from scripts.run_demo import CREDS, HOST_DIR, _stop_on_signals, find_companies, provision, wait  # noqa: E402

FIRST_PORT = 8201


def ports() -> dict[str, int]:
    """The same port for a company in every terminal: its place in the list of companies on this machine."""
    return {cid: FIRST_PORT + i for i, (cid, _) in enumerate(find_companies(list(DOMAINS))[0])}


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) != 0


def lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))          # picks the outgoing interface; nothing is sent
            return s.getsockname()[0]
    except OSError:
        return "<this machine's IP>"


def serve(cmd: list[str], env: dict, ready=None) -> None:
    p = subprocess.Popen([sys.executable, *cmd], cwd=ROOT, env=env)
    try:
        if ready:
            ready(p)
        p.wait()
    except KeyboardInterrupt:
        print("\nstopping ...", flush=True)
    finally:
        if p.poll() is None:
            p.terminate()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()


def admin(a) -> None:
    if not port_free(a.port):
        raise SystemExit(f"Port {a.port} is already in use: a host (or the all-in-one demo) is running. Stop it first.")
    companies, synth = find_companies(a.domains)
    creds = json.loads(CREDS.read_text()) if CREDS.exists() else {}
    host_pw = creds["__host__"] = creds.get("__host__") or secrets.token_urlsafe(9)
    HOST_DIR.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(ROOT), "FED_ADMIN_PASSWORD": host_pw, "FED_PORT": str(a.port),
           "FED_DATA_DIR": str(HOST_DIR), "FED_HOST": "0.0.0.0" if a.lan else "127.0.0.1",
           "FED_DEMO_PORTALS": json.dumps({c: f"http://127.0.0.1:{p}" for c, p in ports().items()} if not a.lan else {})}
    url = f"http://127.0.0.1:{a.port}"

    def ready(p):
        wait(url + "/api/public/ping", p)
        provision(url, host_pw, companies, synth, creds, a.per_round)
        print("\n" + "=" * 78 + f"\nPLATFORM OWNER   sign in at {url}   account: admin   password: {host_pw}\n" + "-" * 78)
        if companies:
            print(f"Company accounts. Start at least {a.per_round} of the same domain, each in its own terminal:")
            for cid, d in companies:
                print(f"  python run.py company {cid:18s} password: {creds[cid]:14s} ({d})")
        else:
            print("No company data on this machine yet: add datasets (python run.py --download) or register companies "
                  "on the Companies page.")
        if a.lan:
            print(f"Other machines reach this host at http://{lan_ip()}:{a.port}")
        print("=" * 78 + "\nCtrl-C stops the host.", flush=True)
    serve(["-m", "fedplatform.server"], env, ready)


def company(a) -> None:
    plan = ports()
    if a.company_id not in plan:
        print(f"No data folder for '{a.company_id}' on this machine." if a.company_id else "Which company?")
        raise SystemExit("Available: " + (", ".join(plan) or "none yet (python run.py --download)"))
    port = a.port or plan[a.company_id]
    if not port_free(port):
        raise SystemExit(f"Port {port} is already in use: this portal is probably running already.")
    url = f"http://127.0.0.1:{port}"

    def ready(p):
        wait(url + "/api/session", p)
        local = a.server.startswith(("http://127.0.0.1", "http://localhost"))
        info = json.loads((company_dir(a.company_id) / "company.json").read_text())
        print("\n" + "=" * 78 + f"\nCOMPANY   {info['name']}   account: {a.company_id}\n"
              + f"Sign in at {a.server if local else url}" + (f"   (or directly at {url})" if local else "")
              + f"\nData stays in data/companies/{a.company_id}. The password comes from the platform owner's terminal.\n"
              + "=" * 78 + "\nCtrl-C stops this portal.", flush=True)
    serve(["-m", "fedplatform.company_app", "--company-dir", str(company_dir(a.company_id)), "--port", str(port),
           "--server", a.server], {**os.environ, "PYTHONPATH": str(ROOT)}, ready)


def main() -> None:
    _stop_on_signals()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="role", required=True)
    h = sub.add_parser("admin", help="the federation host and its console")
    h.add_argument("--domains", nargs="+", choices=list(DOMAINS), default=list(DOMAINS), metavar="DOMAIN")
    h.add_argument("--port", type=int, default=8100)
    h.add_argument("--per-round", type=int, default=2, help="updates that complete a round (default 2)")
    h.add_argument("--lan", action="store_true", help="let companies on other machines connect")
    c = sub.add_parser("company", help="one company's portal")
    c.add_argument("company_id", nargs="?", default="")
    c.add_argument("--server", default="http://127.0.0.1:8100", help="address of the host")
    c.add_argument("--port", type=int)
    a = ap.parse_args()
    admin(a) if a.role == "admin" else company(a)


if __name__ == "__main__":
    main()
