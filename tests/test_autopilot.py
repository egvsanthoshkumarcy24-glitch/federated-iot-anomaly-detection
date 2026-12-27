"""Automatic settings (autotune.py) and the company portal's autopilot. Runs without any downloaded dataset."""
import sys
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fedplatform import autotune, company_app  # noqa: E402
from fedplatform import model as M  # noqa: E402
from fedplatform.server import create_app  # noqa: E402
from tests.test_platform_fixes import DOM, company_folder  # noqa: E402

REC = {"epochs": 2, "lr": 1e-3, "mu": 0.0, "noise": 0.0, "weight_decay": 0.0}


def test_choose_keeps_the_default_unless_clearly_better(monkeypatch):
    x = np.random.default_rng(0).normal(size=(400, 12)).astype(np.float32)
    w = M.init_weights(12, [8], 3, 0)
    monkeypatch.setattr(autotune, "MARGIN", 2.0)          # nothing can be this much better
    t = autotune.choose(w, x, REC)
    assert not t["changed"] and (t["epochs"], t["lr"], t["mu"]) == (2, 1e-3, 0.0)
    assert t["tried"][0]["recommended"] and len(t["tried"]) == len(autotune.candidates(REC))
    monkeypatch.setattr(autotune, "MARGIN", 0.0)
    t = autotune.choose(w, x, REC)
    assert max(c["score"] for c in t["tried"]) == next(
        c["score"] for c in t["tried"] if all(c[k] == t[k] for k in ("epochs", "lr", "mu")))


def test_choose_with_too_little_data_falls_back():
    x = np.zeros((30, 12), np.float32)
    t = autotune.choose(M.init_weights(12, [8], 3, 0), x, REC)
    assert not t["changed"] and t["lr"] == 1e-3 and t["tried"] == []


def make(tmp_path, monkeypatch, min_clients=1):
    monkeypatch.setattr(company_app, "AUTO_POLL", 0.02)
    monkeypatch.setattr(company_app, "AUTO_GAP", 0.05)
    host = TestClient(create_app(tmp_path / "host", admin_password="pw", base_dir=tmp_path / "nobase",
                                 cfg_override={DOM: {"min_clients": min_clients}}, validator=None))
    adm = {"Authorization": "Bearer " + host.post("/api/admin/login", json={"password": "pw"}).json()["token"]}
    pw = host.post("/api/admin/companies", json={"name": "Site A", "domain": DOM, "company_id": "site-a"},
                   headers=adm).json()["password"]
    portal = TestClient(company_app.create_company_app(company_folder(tmp_path), http=host))
    portal.post("/api/login", json={"server": "http://host", "company_id": "site-a", "password": pw}).raise_for_status()
    return host, adm, portal


def until(portal, cond, seconds=60):
    t = time.time()
    while time.time() - t < seconds:
        st = portal.get("/api/state").json()
        if cond(st):
            return st
        time.sleep(0.05)
    raise TimeoutError(st["auto"])


def test_autopilot_runs_one_whole_round(tmp_path, monkeypatch):
    host, adm, portal = make(tmp_path, monkeypatch, min_clients=2)
    portal.post("/api/autopilot", json={"enabled": True, "rounds": 1}).raise_for_status()
    st = until(portal, lambda s: not s["auto"]["enabled"])
    assert st["auto"]["stage"] == "finished" and st["auto"]["error"] is None, st["auto"]
    assert st["trained"]["uploaded"] and st["me"]["submitted_this_round"] and len(st["log"]) == 1
    assert st["tuned"]["tried"] and st["trained"]["params"]["lr"] == st["tuned"]["lr"]


def test_autopilot_keeps_joining_rounds_until_switched_off(tmp_path, monkeypatch):
    host, adm, portal = make(tmp_path, monkeypatch)
    portal.post("/api/autopilot", json={"enabled": True}).raise_for_status()
    st = until(portal, lambda s: len(s["log"]) >= 3)
    assert [x["round"] for x in st["log"][:3]] == [0, 1, 2]
    portal.post("/api/autopilot", json={"enabled": False}).raise_for_status()
    st = until(portal, lambda s: s["job"]["status"] != "running")
    n = len(st["log"])
    time.sleep(0.4)
    assert len(portal.get("/api/state").json()["log"]) == n


def test_autopilot_stops_with_a_reason_when_the_account_is_disabled(tmp_path, monkeypatch):
    host, adm, portal = make(tmp_path, monkeypatch, min_clients=2)
    host.post("/api/admin/companies/site-a/toggle", headers=adm).raise_for_status()
    portal.post("/api/autopilot", json={"enabled": True}).raise_for_status()
    st = until(portal, lambda s: not s["auto"]["enabled"])
    assert st["auto"]["stage"] == "stopped" and "disabled" in st["auto"]["error"]


def test_tuning_never_weakens_the_pull_towards_the_shared_model():
    for mu in (0.0, 1.0, 5.0):
        assert all(c["mu"] >= mu for c in autotune.candidates({**REC, "mu": mu}))


def test_autopilot_uses_the_platform_setting_after_a_rejected_round(tmp_path, monkeypatch):
    host, adm, portal = make(tmp_path, monkeypatch)
    calls, first = [], {}

    def choose(w, x, rec, **kw):
        calls.append(1)
        return {"epochs": 1, "lr": .0077, "mu": 9.0, "tried": [], "changed": True, "seconds": 0, "reason": "test"}

    def validator(d, w):                      # rejects whatever differs from the base model
        first.setdefault(d, w["enc.0.weight"].copy())
        return {"auc": .9 if np.array_equal(first[d], w["enc.0.weight"]) else .5, "rows": 1, "anomalies": 1}
    monkeypatch.setattr(company_app.autotune, "choose", choose)
    host2 = TestClient(create_app(tmp_path / "host2", admin_password="pw", base_dir=tmp_path / "nobase", validator=validator,
                                  cfg_override={DOM: {"min_clients": 1}}))
    a2 = {"Authorization": "Bearer " + host2.post("/api/admin/login", json={"password": "pw"}).json()["token"]}
    pw = host2.post("/api/admin/companies", json={"name": "Site A", "domain": DOM, "company_id": "site-a"}, headers=a2).json()["password"]
    p = TestClient(company_app.create_company_app(tmp_path / "companies" / "site-a", http=host2))
    p.post("/api/login", json={"server": "http://host2", "company_id": "site-a", "password": pw}).raise_for_status()
    p.post("/api/autopilot", json={"enabled": True, "rounds": 3}).raise_for_status()
    st = until(p, lambda s: not s["auto"]["enabled"])
    assert st["log"][0]["lr"] == .0077 and all(x["lr"] != .0077 for x in st["log"][1:]) and len(calls) == 1
    assert "rejected" in st["tuned"]["reason"]
