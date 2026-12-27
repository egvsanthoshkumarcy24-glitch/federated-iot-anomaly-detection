"""Personalised models: some layers stay at the company. Runs without any downloaded dataset."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fedplatform import company_app  # noqa: E402
from fedplatform import model as M  # noqa: E402
from fedplatform.client import HostClient, Workspace, participate, update_of  # noqa: E402
from fedplatform.server import create_app, personal_of  # noqa: E402
from tests.test_platform_fixes import DOM, company_folder  # noqa: E402


@pytest.fixture
def host(tmp_path):
    c = TestClient(create_app(tmp_path / "host", admin_password="pw", base_dir=tmp_path / "nobase", validator=None,
                              cfg_override={DOM: {"min_clients": 1, "personal": True}}))
    c.adm = {"Authorization": "Bearer " + c.post("/api/admin/login", json={"password": "pw"}).json()["token"]}
    c.pw = c.post("/api/admin/companies", json={"name": "Site A", "domain": DOM, "company_id": "site-a"}, headers=c.adm).json()["password"]
    return c


def member(host) -> HostClient:
    hc = HostClient("http://host", http=host)
    hc.login("site-a", host.pw)
    return hc


def test_only_ecg_is_personalised_by_default():
    assert personal_of("healthcare_ecg", {})["layers"] == "dec."
    assert all(personal_of(d, {}) is None for d in ("industrial_pumps", "iot_security", "cold_chain"))
    assert personal_of("healthcare_ecg", {"personal": False}) is None


def test_the_decoder_never_reaches_the_host_and_is_reused_next_round(host, tmp_path):
    ws, hc = Workspace(company_folder(tmp_path)), member(host)
    ws.prepare()
    g0 = hc.model()
    assert g0["personal"]["layers"] == "dec."
    participate(ws, hc, epochs=2, lr=1e-2)
    g1 = hc.model()
    assert g1["round"] == 1
    assert any(not np.array_equal(g0["weights"][k], g1["weights"][k]) for k in g0["weights"] if k.startswith("enc."))
    assert all(np.array_equal(g0["weights"][k], g1["weights"][k]) for k in g0["weights"] if k.startswith("dec."))
    mine = ws.with_own_layers(g1)
    assert all(np.array_equal(mine[k], g1["weights"][k]) for k in mine if k.startswith("enc."))
    assert any(not np.array_equal(mine[k], g1["weights"][k]) for k in mine if k.startswith("dec."))
    assert all(k.startswith("enc.") for k in update_of(mine, g1))


def test_host_refuses_private_layers(host):
    hc = member(host)
    w = hc.model()["weights"]
    r = host.post("/api/v1/update", headers=hc._h(), json={"round": 0, "n_samples": 5, "delta_b64": M.pack(M.delta(w, w))})
    assert r.status_code == 400 and "must not contain" in r.json()["detail"]


def test_own_layers_from_another_federation_are_ignored(host, tmp_path):
    ws, g = Workspace(company_folder(tmp_path)), member(host).model()
    ws.keep_own_layers({k: v + 1 for k, v in g["weights"].items()}, g)
    assert ws.with_own_layers(g)["dec.0.weight"][0, 0] == g["weights"]["dec.0.weight"][0, 0] + 1
    for other in ({**g, "federation": "another"}, {**g, "personal": None}):
        assert np.array_equal(ws.with_own_layers(other)["dec.0.weight"], g["weights"]["dec.0.weight"])


def test_setting_cannot_change_in_the_middle_of_a_round(host):
    url = f"/api/admin/domains/{DOM}/config"
    host.post(url, headers=host.adm, json={"min_clients": 2}).raise_for_status()
    hc = member(host)
    g = hc.model()
    hc.upload(0, 5, update_of(g["weights"], g))
    assert host.post(url, headers=host.adm, json={"personal": False}).status_code == 409
    assert host.post(url, headers=host.adm, json={"personal": True}).status_code == 200


def test_portal_compares_own_model_with_the_shared_one(host, tmp_path, monkeypatch):
    monkeypatch.setattr(company_app, "AUTO_POLL", .02)
    monkeypatch.setattr(company_app, "AUTO_GAP", .02)
    portal = TestClient(company_app.create_company_app(company_folder(tmp_path), http=host))
    portal.post("/api/login", json={"server": "http://host", "company_id": "site-a", "password": host.pw}).raise_for_status()
    portal.post("/api/autopilot", json={"enabled": True, "rounds": 2}).raise_for_status()
    for _ in range(600):
        st = portal.get("/api/state").json()
        if not st["auto"]["enabled"]:
            break
        time.sleep(.05)
    assert st["auto"]["stage"] == "finished" and [x["round"] for x in st["log"]] == [0, 1]
    assert st["shared"]["auc"] is not None and st["global"]["personal"]["layers"] == "dec."
