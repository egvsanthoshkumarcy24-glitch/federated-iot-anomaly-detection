import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedplatform import adapters  # noqa: E402
from fedplatform.company_app import create_company_app  # noqa: E402
from fedplatform.domains import DOMAIN_CHANNELS, WINDOW, generate, summarise  # noqa: E402
from fedplatform.server import create_app  # noqa: E402

VENDOR = ["Temp (C)", "RH %", "Door", "Comp kW", "Vib g", "Ambient"]


def raw_csv(seed, n_normal=600, n_anom=120):
    w, y, _ = generate("cold_chain", n_normal, n_anom, seed, return_windows=True)
    n, T, C = w.shape
    df = pd.DataFrame(w.reshape(n * T, C), columns=VENDOR)
    df.insert(0, "timestamp", np.arange(n * T))
    df["is_anomaly"] = np.repeat(y, T)
    return w, y, df


def test_suggest_mapping_matches_vendor_names():
    m = adapters.suggest_mapping(DOMAIN_CHANNELS["cold_chain"], VENDOR)
    assert m["temp_c"] == "Temp (C)" and m["humidity"] == "RH %" or m["humidity"] is None
    assert m["temp_c"] == "Temp (C)" and m["door_open"] == "Door" and m["ambient_c"] == "Ambient"
    assert len({v for v in m.values() if v}) == len([v for v in m.values() if v])  # no column reused


def test_timeseries_adapter_matches_direct_summarise():
    w, y, df = raw_csv(1)
    mapping = dict(zip(DOMAIN_CHANNELS["cold_chain"], VENDOR))
    x, yy, rep = adapters.from_timeseries(df, "cold_chain", mapping, label_col="is_anomaly", time_col="timestamp")
    np.testing.assert_allclose(x, summarise(w).astype(np.float32), rtol=1e-4, atol=1e-4)
    assert (yy == y).all() and rep["windows_used"] == len(y)


def test_adapter_errors_and_missing_values():
    w, y, df = raw_csv(1)
    mapping = dict(zip(DOMAIN_CHANNELS["cold_chain"], VENDOR))
    with pytest.raises(adapters.AdapterError, match="unmapped"):
        adapters.from_timeseries(df, "cold_chain", {**mapping, "humidity": ""})
    with pytest.raises(adapters.AdapterError, match="two channels"):
        adapters.from_timeseries(df, "cold_chain", {**mapping, "humidity": "Temp (C)"})
    with pytest.raises(adapters.AdapterError, match="at least 10"):
        adapters.from_timeseries(df.head(100), "cold_chain", mapping)
    df2 = df.copy(); df2["is_anomaly"] = 2
    with pytest.raises(adapters.AdapterError, match="0 .normal. and 1"):
        adapters.from_timeseries(df2, "cold_chain", mapping, label_col="is_anomaly")
    # a few scattered NaNs are interpolated (no window lost); a window that is mostly NaN is dropped
    df3 = df.copy()
    df3.loc[5, "Temp (C)"] = np.nan
    df3.loc[0:WINDOW - 1, "Vib g"] = np.nan  # whole first window broken
    x, yy, rep = adapters.from_timeseries(df3, "cold_chain", mapping, label_col="is_anomaly")
    assert np.isfinite(x).all() and rep["windows_dropped_missing"] == 1


def test_features_mode_by_position_and_name():
    x, y, _ = generate("manufacturing", 100, 20, 1)
    from fedplatform.domains import COHORT_SCHEMAS
    df = pd.DataFrame(x, columns=COHORT_SCHEMAS["manufacturing"]); df["label"] = y
    xx, yy, rep = adapters.from_features(df, "manufacturing", "label")
    assert rep["matched"] == "by name" and xx.shape == x.shape
    df.columns = [f"c{i}" for i in range(36)] + ["label"]
    assert adapters.from_features(df, "manufacturing", "label")[2]["matched"] == "by position"
    with pytest.raises(adapters.AdapterError):
        adapters.from_features(df.iloc[:, :20], "manufacturing")


def test_company_app_full_flow_with_two_companies(tmp_path):
    srv = TestClient(create_app(tmp_path, admin_token="adm", cohort_cfg={"min_clients": 2}))
    keys = [srv.post("/admin/register", headers={"X-Admin-Token": "adm"},
                     json={"company": n, "cohort": "cold_chain"}).json()["api_key"] for n in "AB"]
    apps = [TestClient(create_company_app(http=srv)) for _ in keys]
    for seed, (app, key) in enumerate(zip(apps, keys), start=1):
        assert app.post("/api/round", json={}).status_code == 409  # must connect/prepare first
        info = app.post("/api/connect", json={"server": "x", "key": key}).json()
        assert info["cohort"] == "cold_chain" and info["channels"] == DOMAIN_CHANNELS["cold_chain"]
        _, _, df = raw_csv(seed)
        up = app.post("/api/upload?filename=raw.csv", content=df.to_csv(index=False).encode()).json()
        assert up["suggested_mapping"]["temp_c"] == "Temp (C)"
        prep = app.post("/api/prepare", json={"mapping": {k: v for k, v in up["suggested_mapping"].items()},
                                              "label_col": "is_anomaly", "time_col": "timestamp"})
        assert prep.status_code == 200, prep.text
    # unmapped channel -> readable 400
    bad = apps[0].post("/api/prepare", json={"mapping": {"temp_c": "Temp (C)"}})
    assert bad.status_code == 400 and "unmapped" in bad.json()["detail"]
    r1 = apps[0].post("/api/round", json={"epochs": 1}).json()
    assert not r1["server"]["aggregated"]
    # second submit in same round is rejected by the coordinator and surfaced clearly
    dup = apps[0].post("/api/round", json={"epochs": 1})
    assert dup.status_code == 409 and "coordinator" in dup.json()["detail"]
    r2 = apps[1].post("/api/round", json={"epochs": 1}).json()
    assert r2["server"]["aggregated"] and r2["server"]["new_round"] == 1
    ev = apps[0].post("/api/evaluate").json()
    assert ev["round"] == 1 and "auc" in ev["eval"]
    assert srv.get("/public/status").json()["cohorts"]["cold_chain"]["round"] == 1
    # the coordinator's state holds no CSV content
    blob = b"".join(p.read_bytes() for p in Path(tmp_path).iterdir() if p.suffix == ".json")
    assert b"Temp (C)" not in blob and b"is_anomaly" not in blob
    assert apps[0].get("/").status_code == 200


def test_bad_key_rejected():
    import tempfile
    srv = TestClient(create_app(tempfile.mkdtemp(), admin_token="adm"))
    app = TestClient(create_company_app(http=srv))
    r = app.post("/api/connect", json={"server": "x", "key": "wrong"})
    assert r.status_code == 401
