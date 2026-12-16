"""Regression tests for the v3 platform fixes (same bug classes as fixed in v2, plus v3-specific ones).

Runs without any downloaded dataset: the company folder holds a small cached prepared.npz.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fedplatform import model as M  # noqa: E402
from fedplatform.datasets import Prepared, module  # noqa: E402
from fedplatform.server import create_app, json_safe  # noqa: E402

DOM = "industrial_pumps"


@pytest.fixture
def host(tmp_path):
    app = create_app(tmp_path / "host", admin_password="pw", base_dir=tmp_path / "nobase",
                     cfg_override={DOM: {"min_clients": 2}}, validator=None)
    c = TestClient(app)
    c.admin = {"Authorization": f"Bearer {c.post('/api/admin/login', json={'password': 'pw'}).json()['token']}"}
    return c


def register(c, name, **kw):
    r = c.post("/api/admin/companies", json={"name": name, "domain": DOM, **kw}, headers=c.admin)
    assert r.status_code == 200, r.text
    j = r.json()
    tok = c.post("/api/v1/login", json={"company_id": j["company_id"], "password": j["password"]}).json()["token"]
    return j, {"Authorization": f"Bearer {tok}"}


def zero_delta(c, h):
    w = M.unpack(c.get("/api/v1/model", headers=h).json()["weights_b64"])
    return M.pack({k: np.zeros_like(v) for k, v in w.items()})


def company_folder(tmp_path, cid="site-a", seed=0) -> Path:
    """A company folder whose data is already prepared (no raw files needed)."""
    d = tmp_path / "companies" / cid
    d.mkdir(parents=True)
    dim = len(module(DOM).FEATURES)
    r = np.random.default_rng(seed)
    x_test = np.vstack([r.normal(size=(300, dim)), r.normal(3, 1, size=(40, dim))]).astype(np.float32)
    y = np.r_[np.zeros(300, int), np.ones(40, int)]
    Prepared(x_train=r.normal(size=(800, dim)).astype(np.float32), x_val=r.normal(size=(200, dim)).astype(np.float32),
             x_test=x_test, y_test=y, cat_test=np.where(y == 1, "spike", "normal"),
             meta={"split": "test fixture"}).save(d / "prepared.npz")
    (d / "company.json").write_text(json.dumps({"company_id": cid, "name": "Site A", "domain": DOM, "entities": []}))
    return d


def test_json_safe_replaces_non_finite_values():
    assert json_safe({"a": float("nan"), "b": [1.0, float("inf")], "c": {"d": -float("inf"), "e": 2}}) == \
        {"a": None, "b": [1.0, None], "c": {"d": None, "e": 2}}


def test_non_finite_numbers_rejected_or_dropped_and_dashboards_stay_valid(host):
    _, ha = register(host, "A")
    body = {"round": 0, "n_samples": 10, "delta_b64": zero_delta(host, ha), "train_loss": float("nan")}
    r = host.post("/api/v1/update", headers={**ha, "content-type": "application/json"}, content=json.dumps(body))
    assert r.status_code == 400 and "finite" in r.json()["detail"]
    # NaN inside the reported metrics is dropped, not stored
    body.update(train_loss=0.5, metrics_after={"auc": float("nan"), "fpr": 0.01})
    r = host.post("/api/v1/update", headers={**ha, "content-type": "application/json"}, content=json.dumps(body))
    assert r.status_code == 200
    _, hb = register(host, "B")
    host.post("/api/v1/update", headers=hb, json={"round": 0, "n_samples": 10, "delta_b64": zero_delta(host, hb)})
    for path in ("/api/admin/overview", f"/api/admin/domains/{DOM}"):
        assert host.get(path, headers=host.admin).status_code == 200, path
    assert host.get("/api/v1/me", headers=ha).status_code == 200
    rec = host.get(f"/api/admin/domains/{DOM}", headers=host.admin).json()["history"][0]
    mine = next(x for x in rec["clients"] if x["company"] == "A")
    assert mine["metrics_after"] == {"fpr": 0.01}


def test_register_validates_names_ids_and_passwords(host):
    adm = host.admin
    assert host.post("/api/admin/companies", json={"name": "  ", "domain": DOM}, headers=adm).status_code == 400
    assert host.post("/api/admin/companies", json={"name": "x" * 81, "domain": DOM}, headers=adm).status_code == 400
    assert host.post("/api/admin/companies", json={"name": "X", "domain": DOM, "company_id": "../evil"}, headers=adm).status_code == 400
    assert host.post("/api/admin/companies", json={"name": "X", "domain": DOM, "password": "123"}, headers=adm).status_code == 400
    j, _ = register(host, "  ***  ")              # no letters or digits: still gets a usable id
    assert j["company_id"] == "company"
    j, _ = register(host, "  Acme Ltd  ")
    assert j["company_id"] == "acme-ltd"
    names = {c["name"] for c in host.get("/api/admin/overview", headers=adm).json()["companies"]}
    assert "Acme Ltd" in names


def test_config_rejects_bad_clip_limit(host):
    for bad in (0, -1):
        r = host.post(f"/api/admin/domains/{DOM}/config", json={"max_update_norm": bad}, headers=host.admin)
        assert r.status_code == 400
    assert host.post(f"/api/admin/domains/{DOM}/config", json={"max_update_norm": 5}, headers=host.admin).status_code == 200


def test_failed_validation_is_retried_and_not_reported_available(tmp_path):
    calls = []

    def flaky(domain, w):
        calls.append(domain)
        if len(calls) == 1:
            raise RuntimeError("platform data not ready")
        return {"auc": 0.9}
    app = create_app(tmp_path / "host", admin_password="pw", base_dir=tmp_path / "nobase", validator=flaky)
    c = TestClient(app)
    adm = {"Authorization": f"Bearer {c.post('/api/admin/login', json={'password': 'pw'}).json()['token']}"}
    first = c.get(f"/api/admin/domains/{DOM}", headers=adm).json()
    assert first["validation_available"] is False and "error" in first["validation0"]
    second = c.get(f"/api/admin/domains/{DOM}", headers=adm).json()
    assert second["validation_available"] is True and second["validation0"]["auc"] == 0.9


def test_portal_validation_state_reset_and_log_status(tmp_path, monkeypatch):
    from fedplatform import client
    from fedplatform.company_app import create_company_app
    real_prepare = client.Workspace.prepare
    # this fixture has no raw files, so a forced re-featurize just reloads the cache (it stands for a new data batch)
    monkeypatch.setattr(client.Workspace, "prepare", lambda self, force=False: real_prepare(self, force=False))
    app = create_app(tmp_path / "host", admin_password="pw", base_dir=tmp_path / "nobase",
                     cfg_override={DOM: {"min_clients": 2}}, validator=None)
    host = TestClient(app)
    adm = {"Authorization": f"Bearer {host.post('/api/admin/login', json={'password': 'pw'}).json()['token']}"}
    pw = host.post("/api/admin/companies", json={"name": "Site A", "domain": DOM, "company_id": "site-a"},
                   headers=adm).json()["password"]
    portal = TestClient(create_company_app(company_folder(tmp_path), http=host))

    def wait():
        for _ in range(600):
            j = portal.get("/api/state").json()["job"]
            if j and j["status"] != "running":
                assert j["status"] == "done", j["error"]
                return
            time.sleep(0.05)
        raise TimeoutError

    assert portal.post("/api/login", json={"server": "", "company_id": "site-a", "password": pw}).status_code == 422
    portal.post("/api/login", json={"server": "http://host", "company_id": "site-a", "password": pw}).raise_for_status()
    portal.post("/api/data/prepare"); wait()
    portal.post("/api/model/download"); wait()
    for bad in ({"epochs": 0}, {"epochs": 51}, {"lr": 0}, {"lr": -1}, {"mu": -1}, {"dp_clip": 0}, {"dp_noise": -1}):
        assert portal.post("/api/train", json=bad).status_code == 422, bad
    assert portal.post("/api/train", json={"dp_noise": 1}).status_code == 400          # noise without a clip norm
    portal.post("/api/train", json={"epochs": 1}); wait()
    assert portal.get("/api/state").json()["trained"] is not None
    portal.post("/api/data/prepare"); wait()            # reloading the same cached data keeps the local model
    assert portal.get("/api/state").json()["trained"] is not None
    # a new data batch (re-featurize) invalidates a not-yet-uploaded local model
    portal.post("/api/data/prepare?force=true"); wait()
    assert portal.get("/api/state").json()["trained"] is None
    assert portal.post("/api/upload").status_code == 409
    portal.post("/api/train", json={"epochs": 1}); wait()
    res = portal.post("/api/upload").json()
    assert res["accepted"] and not res["aggregated"]
    # another company completes the round: the portal sees the new global round (log status is derived from it)
    pb = host.post("/api/admin/companies", json={"name": "Site B", "domain": DOM}, headers=adm).json()
    hb = {"Authorization": f"Bearer {host.post('/api/v1/login', json={'company_id': pb['company_id'], 'password': pb['password']}).json()['token']}"}
    host.post("/api/v1/update", headers=hb, json={"round": 0, "n_samples": 5, "delta_b64": zero_delta(host, hb)}).raise_for_status()
    portal.post("/api/refresh").raise_for_status()
    st = portal.get("/api/state").json()
    assert st["me"]["round"] == 1 and st["log"][0]["round"] == 0
