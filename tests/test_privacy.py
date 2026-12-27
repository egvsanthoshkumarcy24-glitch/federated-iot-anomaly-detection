"""Differential privacy: accounting, noise, and the budget in the portal. Runs without any downloaded dataset."""
import json
import math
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
from fedplatform import privacy as P  # noqa: E402
from fedplatform.client import HostClient, Workspace, participate  # noqa: E402
from fedplatform.datasets import module  # noqa: E402
from fedplatform.server import create_app  # noqa: E402
from tests.test_platform_fixes import DOM, company_folder  # noqa: E402

DIM = len(module(DOM).FEATURES)


def test_accounting_matches_known_values():
    r = P.rdp_step(256 / 60000, 1.1) * 14062          # MNIST example of the DP-SGD literature: epsilon about 3.0
    old = min(x + math.log(1e5) / (a - 1) for a, x in zip(P.ORDERS, r))
    assert old == pytest.approx(3.01, abs=.01) and P.epsilon_of(r, 1e-5) < old
    assert 4.377 <= P.epsilon_of(P.rdp_step(1.0, 1.0), 1e-5) < 4.8        # exact value of one Gaussian release: 4.377
    assert np.allclose(P.rdp_step(.999999, 2.0)[:5], P.rdp_step(1.0, 2.0)[:5], rtol=1e-3)


def test_calibration_uses_the_budget_and_never_exceeds_it():
    q, steps = P.steps_for(7600, 1)
    before = [P.Ledger.scale_cost()]
    for eps in (1., 4.):
        s = P.calibrate(before, q, steps * 10, eps, 1e-5)
        got = P.epsilon_of(P.total(before + [{"q": q, "sigma": s, "steps": steps * 10}]), 1e-5)
        assert .98 * eps < got <= eps
    with pytest.raises(ValueError, match="used up"):
        P.calibrate(before, q, steps, .1, 1e-5)


def test_one_row_can_change_a_step_only_by_the_clip():
    """Without noise and with every row in the batch, adding an extreme row moves the summed gradient by at most CLIP."""
    w = M.init_weights(6, [8], 3, 0)
    x = np.random.default_rng(0).normal(size=(50, 6)).astype(np.float32)
    seen = []

    class Spy(P.torch.optim.SGD):
        def __init__(self, ps, lr):
            super().__init__(ps, lr=lr)

        def step(self):
            seen.append(np.concatenate([p.grad.numpy().ravel().copy() for g in self.param_groups for p in g["params"]]))
    keep, P.torch.optim.Adam = P.torch.optim.Adam, Spy
    try:
        for d in (x, np.vstack([x, np.full((1, 6), 1e3, np.float32)])):
            P.train(w, d, 1.0, 1, 0.0, .1, 0)
    finally:
        P.torch.optim.Adam = keep
    assert np.linalg.norm(seen[1] * 51 - seen[0] * 50) <= P.CLIP * 1.001


def test_noise_has_the_promised_size():
    w = M.init_weights(6, [8], 3, 0)
    a, b = (P.private_scaler(np.zeros((1000, 40)), np.zeros(40), np.ones(40), np.random.default_rng(s)).mu for s in (1, 2))
    assert np.std(a - b) == pytest.approx(math.sqrt(2) * P.SCALE_SIGMA * 2 * math.sqrt(40) / 1000, rel=.35)
    x = np.zeros((40, 6), np.float32)
    assert any(not np.array_equal(v, P.train(w, x, .5, 2, 1.0, .01, 2)[k]) for k, v in P.train(w, x, .5, 2, 1.0, .01, 1).items())


class Val:
    def __call__(self, d, w):
        return {"auc": .9, "rows": 1, "anomalies": 1}

    def scale(self, d):
        return {"mu": [0.] * DIM, "sd": [1.] * DIM}


@pytest.fixture
def host(tmp_path):
    c = TestClient(create_app(tmp_path / "host", admin_password="pw", base_dir=tmp_path / "nobase", validator=Val(),
                              cfg_override={DOM: {"min_clients": 1}}))
    c.adm = {"Authorization": "Bearer " + c.post("/api/admin/login", json={"password": "pw"}).json()["token"]}
    c.pw = c.post("/api/admin/companies", json={"name": "Site A", "domain": DOM, "company_id": "site-a"}, headers=c.adm).json()["password"]
    return c


def open_portal(host, tmp_path):
    p = TestClient(company_app.create_company_app(tmp_path / "companies" / "site-a", http=host))
    p.post("/api/login", json={"server": "http://host", "company_id": "site-a", "password": host.pw}).raise_for_status()
    p.post("/api/data/prepare"), done(p)
    p.post("/api/model/download"), done(p)
    return p


def done(p, ok=True):
    for _ in range(900):
        j = p.get("/api/state").json()["job"]
        if j["status"] != "running":
            assert (j["status"] == "done") == ok, j["error"]
            return j
        time.sleep(.03)
    raise TimeoutError


def one_round(p):
    p.post("/api/train", json={"auto": True}).raise_for_status(), done(p)
    p.post("/api/upload").raise_for_status()
    p.post("/api/model/download"), done(p)


def test_portal_spends_the_budget_and_then_refuses(host, tmp_path):
    company_folder(tmp_path)
    p = open_portal(host, tmp_path)
    r = p.post("/api/privacy", json={"enabled": True, "epsilon": 4, "rounds": 2}).json()
    assert r["enabled"] and r["rounds_left"] == 2 and r["spent"] == 0
    one_round(p)
    st = p.get("/api/state").json()
    assert 0 < st["privacy"]["spent"] < 4 and st["privacy"]["rounds_left"] == 1 and st["tuned"] is None
    sent = host.get(f"/api/admin/domains/{DOM}", headers=host.adm).json()["history"][0]["clients"][0]
    assert sent["dp"]["epsilon"] == 4 and sent["train_loss"] is None and not sent["metrics_before"] and not sent["metrics_after"]
    assert sent["train_seconds"] is None

    p = open_portal(host, tmp_path)                                    # a restart does not give the budget back
    assert p.get("/api/state").json()["privacy"]["rounds_left"] == 1
    one_round(p)
    spent = p.get("/api/state").json()["privacy"]["spent"]
    assert 3.8 < spent <= 4
    p.post("/api/train", json={"auto": True})
    assert "budget used up" in done(p, ok=False)["error"]
    assert p.get("/api/state").json()["privacy"]["spent"] == spent
    p.post("/api/autopilot", json={"enabled": True}).raise_for_status()
    for _ in range(200):
        a = p.get("/api/state").json()["auto"]
        if not a["enabled"]:
            break
        time.sleep(.05)
    assert a["stage"] == "stopped" and "budget used up" in a["error"]


def test_unprotected_updates_are_counted_and_private_layers_kept_apart(host, tmp_path):
    folder = company_folder(tmp_path)
    p = open_portal(host, tmp_path)
    p.post("/api/privacy", json={"enabled": True, "epsilon": 8, "rounds": 5}).raise_for_status()
    one_round(p)
    p.post("/api/privacy", json={"enabled": False}).raise_for_status()
    one_round(p)
    assert p.get("/api/state").json()["privacy"]["unprotected"] == 1
    ws = Workspace(folder)
    plain = ws._own_file
    ws.ledger.d["enabled"] = True
    assert ws._own_file != plain


def test_headless_client_respects_the_ledger(host, tmp_path):
    ws, hc = Workspace(company_folder(tmp_path)), HostClient("http://host", http=host)
    hc.login("site-a", host.pw)
    ws.prepare()
    ws.ledger.plan(4, 3, len(ws.data.x_train), 3)
    participate(ws, hc)
    c = host.get(f"/api/admin/domains/{DOM}", headers=host.adm).json()["history"][0]["clients"][0]
    assert c["dp"]["spent"] > 0 and not c["metrics_after"]
    led = json.loads((ws.dir / "privacy.json").read_text())
    assert [e["what"] for e in led["spent"]] == ["mean and std", "training"]


def test_needs_public_reference_values(tmp_path):
    h = TestClient(create_app(tmp_path / "host", admin_password="pw", base_dir=tmp_path / "nobase", validator=None))
    adm = {"Authorization": "Bearer " + h.post("/api/admin/login", json={"password": "pw"}).json()["token"]}
    h.pw = h.post("/api/admin/companies", json={"name": "Site A", "domain": DOM, "company_id": "site-a"}, headers=adm).json()["password"]
    company_folder(tmp_path)
    p = open_portal(h, tmp_path)
    assert p.post("/api/privacy", json={"enabled": True}).status_code == 409
