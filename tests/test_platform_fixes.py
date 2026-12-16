"""Regression tests for the platform fixes and the new dashboards (v2 port of the v1 UI)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedplatform import adapters  # noqa: E402
from fedplatform import model as M  # noqa: E402
from fedplatform.company_app import create_company_app  # noqa: E402
from fedplatform.domains import COHORT_SCHEMAS, DOMAIN_CHANNELS, generate  # noqa: E402
from fedplatform.server import create_app  # noqa: E402

ADMIN = {"X-Admin-Token": "adm"}
VENDOR = ["Temp (C)", "RH %", "Door", "Comp kW", "Vib g", "Ambient"]


@pytest.fixture
def srv(tmp_path):
    return TestClient(create_app(tmp_path, admin_token="adm", cohort_cfg={"min_clients": 2}))


def reg(c, name, cohort="cold_chain"):
    r = c.post("/admin/register", headers=ADMIN, json={"company": name, "cohort": cohort})
    assert r.status_code == 200, r.text
    return r.json()["api_key"]


def raw_csv(seed):
    w, y, _ = generate("cold_chain", 300, 60, seed, return_windows=True)
    n, T, C = w.shape
    df = pd.DataFrame(w.reshape(n * T, C), columns=VENDOR)
    df.insert(0, "timestamp", np.arange(n * T))
    df["is_anomaly"] = np.repeat(y, T)
    return df


def zero_delta():
    base = M.init_weights(len(COHORT_SCHEMAS["cold_chain"]), 32, 8, 1234)
    return M.pack({k: np.zeros_like(v) for k, v in base.items()})


def test_adapter_works_on_read_only_frames():
    # pandas 3 (copy-on-write) returns read-only arrays from to_numpy(); missing values must still be filled.
    df = raw_csv(1)
    df.loc[3, "Temp (C)"] = np.nan
    mapping = dict(zip(DOMAIN_CHANNELS["cold_chain"], VENDOR))
    x, _, rep = adapters.from_timeseries(df, "cold_chain", mapping, label_col="is_anomaly")
    assert np.isfinite(x).all() and rep["windows_dropped_missing"] == 0


def test_non_finite_train_loss_rejected_and_status_stays_valid_json(srv):
    h = {"Authorization": f"Bearer {reg(srv, 'A')}"}
    body = {"round": 0, "n_samples": 10, "delta_b64": zero_delta(), "train_loss": float("nan")}
    r = srv.post("/v1/update", headers={**h, "content-type": "application/json"},
                 content=json.dumps(body))  # json.dumps emits a bare NaN literal
    assert r.status_code == 400 and "finite" in r.json()["detail"]
    assert srv.get("/public/status").status_code == 200


def test_register_validates_company_name(srv):
    assert srv.post("/admin/register", headers=ADMIN, json={"company": "", "cohort": "cold_chain"}).status_code == 422
    assert srv.post("/admin/register", headers=ADMIN, json={"company": "   ", "cohort": "cold_chain"}).status_code == 400
    reg(srv, "  Acme  ")
    assert srv.get("/public/status").json()["cohorts"]["cold_chain"]["members"] == ["Acme"]


def test_status_lists_submitted_companies(srv):
    a, _ = reg(srv, "A"), reg(srv, "B")
    srv.post("/v1/update", headers={"Authorization": f"Bearer {a}"},
             json={"round": 0, "n_samples": 10, "delta_b64": zero_delta(), "train_loss": 0.5})
    co = srv.get("/public/status").json()["cohorts"]["cold_chain"]
    assert co["submitted"] == ["A"] and co["waiting_for"] == 1 and co["max_update_norm"] > 0


def test_company_app_validation_and_state_reset(srv):
    key = reg(srv, "A")
    app = TestClient(create_company_app(http=srv))
    app.post("/api/connect", json={"server": "http://coordinator", "key": key}).raise_for_status()
    assert app.post("/api/upload?filename=empty.csv", content=b"").status_code == 400
    up = app.post("/api/upload?filename=a.csv", content=raw_csv(1).to_csv(index=False).encode()).json()
    assert app.post("/api/prepare", json={"mapping": up["suggested_mapping"], "window": 1}).status_code == 422
    assert app.post("/api/prepare", json={"mapping": up["suggested_mapping"], "mode": "bogus"}).status_code == 422
    mapping = dict(zip(DOMAIN_CHANNELS["cold_chain"], VENDOR))
    app.post("/api/prepare", json={"mapping": mapping, "label_col": "is_anomaly"}).raise_for_status()
    assert app.get("/api/state").json()["report"] is not None
    for bad in ({"epochs": 0}, {"lr": 0}, {"lr": 5}, {"dp_clip": -1}):
        assert app.post("/api/round", json=bad).status_code == 422, bad
    # A new upload invalidates the previous preparation report.
    app.post("/api/upload?filename=b.csv", content=raw_csv(2).to_csv(index=False).encode()).raise_for_status()
    assert app.get("/api/state").json()["report"] is None
    assert app.post("/api/round", json={}).status_code == 409


def test_company_app_federation_and_evaluation_history(srv):
    key = reg(srv, "A")
    app = TestClient(create_company_app(http=srv))
    app.post("/api/connect", json={"server": "http://coordinator", "key": key}).raise_for_status()
    app.post("/api/upload?filename=a.csv", content=raw_csv(1).to_csv(index=False).encode()).raise_for_status()
    mapping = dict(zip(DOMAIN_CHANNELS["cold_chain"], VENDOR))
    app.post("/api/prepare", json={"mapping": mapping, "label_col": "is_anomaly"}).raise_for_status()
    assert app.get("/api/federation").json() == {"cohort": "cold_chain", "round": 0, "submitted_this_round": False}
    app.post("/api/round", json={"epochs": 1}).raise_for_status()
    assert app.get("/api/federation").json()["submitted_this_round"] is True
    ev = app.post("/api/evaluate").json()
    st = app.get("/api/state").json()
    assert st["evals"][-1]["round"] == ev["round"] == 0 and len(st["log"]) == 1
    assert st["server"] == "http://coordinator"


def test_dashboards_and_shared_assets_are_served(srv):
    page = srv.get("/")
    assert page.status_code == 200 and "/platform-ui/coordinator.js" in page.text
    for path in ("/platform-ui/coordinator.js", "/platform-ui/platform.css", "/demo-ui/styles.css",
                 "/demo-ui/ui.js", "/demo-ui/assets/logo.svg"):
        assert srv.get(path).status_code == 200, path
    app = TestClient(create_company_app(http=srv))
    page = app.get("/")
    assert page.status_code == 200 and "/platform-ui/company.js" in page.text
    assert app.get("/platform-ui/company.js").status_code == 200
    assert app.get("/demo-ui/ui.js").status_code == 200
