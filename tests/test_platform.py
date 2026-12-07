import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedplatform import model as M  # noqa: E402
from fedplatform.client import FedClient, LocalData  # noqa: E402
from fedplatform.domains import COHORT_SCHEMAS, generate  # noqa: E402
from fedplatform.server import create_app  # noqa: E402

ADMIN = {"X-Admin-Token": "adm"}


@pytest.fixture
def env(tmp_path):
    app = create_app(tmp_path, admin_token="adm", cohort_cfg={"min_clients": 2, "max_update_norm": 5.0})
    return TestClient(app), tmp_path


def reg(c, name, cohort="cold_chain"):
    r = c.post("/admin/register", headers=ADMIN, json={"company": name, "cohort": cohort})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['api_key']}"}


def fake_delta(scale, seed=0):
    rng = np.random.default_rng(seed)
    base = M.init_weights(len(COHORT_SCHEMAS["cold_chain"]), 32, 8, 1234)
    return {k: (rng.normal(0, scale, v.shape)).astype(np.float32) for k, v in base.items()}


def test_auth_required(env):
    c, _ = env
    assert c.get("/v1/model").status_code == 401
    assert c.get("/v1/model", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert c.post("/admin/register", json={"company": "x", "cohort": "cold_chain"}).status_code == 403
    assert c.post("/admin/register", headers=ADMIN, json={"company": "x", "cohort": "bogus"}).status_code == 400


def test_all_companies_in_cohort_get_same_base_model(env):
    c, _ = env
    a, b = reg(c, "A"), reg(c, "B")
    wa = M.unpack(c.get("/v1/model", headers=a).json()["weights_b64"])
    wb = M.unpack(c.get("/v1/model", headers=b).json()["weights_b64"])
    assert all(np.array_equal(wa[k], wb[k]) for k in wa)


def test_fedavg_is_sample_weighted_and_exact(env):
    c, _ = env
    a, b = reg(c, "A"), reg(c, "B")
    base = M.unpack(c.get("/v1/model", headers=a).json()["weights_b64"])
    da, db = fake_delta(0.001, 1), fake_delta(0.001, 2)
    assert M.norm(da) < 5 and M.norm(db) < 5
    r1 = c.post("/v1/update", headers=a, json={"round": 0, "n_samples": 100, "delta_b64": M.pack(da)}).json()
    assert r1["accepted"] and not r1["aggregated"]
    r2 = c.post("/v1/update", headers=b, json={"round": 0, "n_samples": 300, "delta_b64": M.pack(db)}).json()
    assert r2["aggregated"] and r2["new_round"] == 1
    new = M.unpack(c.get("/v1/model", headers=a).json()["weights_b64"])
    for k in base:
        np.testing.assert_allclose(new[k], base[k] + 0.25 * da[k] + 0.75 * db[k], atol=1e-5)


def test_stale_duplicate_and_bad_updates_rejected(env):
    c, _ = env
    a = reg(c, "A"); reg(c, "B")
    d = M.pack(fake_delta(0.001))
    assert c.post("/v1/update", headers=a, json={"round": 5, "n_samples": 10, "delta_b64": d}).status_code == 409
    assert c.post("/v1/update", headers=a, json={"round": 0, "n_samples": 10, "delta_b64": d}).status_code == 200
    assert c.post("/v1/update", headers=a, json={"round": 0, "n_samples": 10, "delta_b64": d}).status_code == 409
    b = reg(c, "C")
    bad = fake_delta(0.001); bad["enc.0.weight"][0, 0] = np.nan
    assert c.post("/v1/update", headers=b, json={"round": 0, "n_samples": 10, "delta_b64": M.pack(bad)}).status_code == 400
    wrong = {"x": np.zeros(3, np.float32)}
    assert c.post("/v1/update", headers=b, json={"round": 0, "n_samples": 10, "delta_b64": M.pack(wrong)}).status_code == 400
    assert c.post("/v1/update", headers=b, json={"round": 0, "n_samples": 0, "delta_b64": d}).status_code == 400
    assert c.post("/v1/update", headers=b, json={"round": 0, "n_samples": 10, "delta_b64": "###"}).status_code == 400


def test_oversized_update_is_clipped(env):
    c, _ = env
    a, b = reg(c, "A"), reg(c, "B")
    big = fake_delta(1.0)
    assert M.norm(big) > 5
    r = c.post("/v1/update", headers=a, json={"round": 0, "n_samples": 10, "delta_b64": M.pack(big)}).json()
    assert r["clipped"]
    c.post("/v1/update", headers=b, json={"round": 0, "n_samples": 10, "delta_b64": M.pack(fake_delta(0.0, 3))})
    step = c.get("/public/status").json()["cohorts"]["cold_chain"]["history"][-1]["global_step_norm"]
    assert step <= 0.5 * 5.0 + 1e-3  # one clipped update at weight 0.5 -> step <= 2.5


def test_cohorts_are_isolated(env):
    c, _ = env
    cc, mf = reg(c, "A", "cold_chain"), reg(c, "F", "manufacturing")
    assert c.get("/v1/model", headers=cc).json()["cohort"] == "cold_chain"
    assert c.get("/v1/model", headers=mf).json()["cohort"] == "manufacturing"
    d = M.pack(fake_delta(0.001))
    c.post("/v1/update", headers=cc, json={"round": 0, "n_samples": 10, "delta_b64": d})
    assert c.get("/public/status").json()["cohorts"]["manufacturing"]["round"] == 0


def test_state_survives_restart_and_server_stores_no_raw_data(env):
    c, tmp = env
    a, b = reg(c, "A"), reg(c, "B")
    d = M.pack(fake_delta(0.001))
    c.post("/v1/update", headers=a, json={"round": 0, "n_samples": 10, "delta_b64": d})
    c.post("/v1/update", headers=b, json={"round": 0, "n_samples": 10, "delta_b64": d})
    c2 = TestClient(create_app(tmp, admin_token="adm"))
    assert c2.get("/v1/model", headers=a).json()["round"] == 1
    assert sorted(p.suffix for p in Path(tmp).iterdir()) == [".json", ".npz", ".npz"]  # weights + state only


def test_end_to_end_client_never_uploads_data_and_local_scaler_stays_local(env):
    c, _ = env
    key = {}
    clients = []
    for i, name in enumerate(["A", "B"]):
        h = reg(c, name)
        x, y, _ = generate("cold_chain", 300, 60, i + 1)
        fc = FedClient("", h["Authorization"].split()[1], LocalData(x, y), http=c)
        clients.append(fc)
    for _ in range(2):
        for fc in clients:
            rec = fc.participate(epochs=1)
    assert rec["server"]["aggregated"]
    assert c.get("/public/status").json()["cohorts"]["cold_chain"]["round"] == 2
    # two companies have different calibration -> different local scalers, never sent anywhere
    assert not np.allclose(clients[0].data.mu, clients[1].data.mu)
