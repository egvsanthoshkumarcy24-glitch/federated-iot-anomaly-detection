"""One bad update: retry without a company, and the size limit. Runs without any downloaded dataset."""
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fedplatform import model as M  # noqa: E402
from fedplatform.gate import leave_one_out  # noqa: E402
from fedplatform.server import create_app  # noqa: E402
from tests.test_platform_fixes import DOM, register  # noqa: E402

KEY = "dec.0.bias"


def host(tmp_path, n, **cfg):
    """The fake validator dislikes a large bias, so a test decides exactly which merges pass."""
    first = {}

    def validator(d, w):
        first.setdefault(d, w[KEY].copy())
        return {"auc": 0.9 - abs(float((w[KEY] - first[d]).mean())), "rows": 1, "anomalies": 1}
    c = TestClient(create_app(tmp_path / "host", admin_password="pw", base_dir=tmp_path / "nobase", validator=validator,
                              cfg_override={DOM: {"min_clients": n, **cfg}}))
    c.admin = {"Authorization": f"Bearer {c.post('/api/admin/login', json={'password': 'pw'}).json()['token']}"}
    c.members = [register(c, f"Site {i}")[1] for i in range(n)]
    c.ref = M.unpack(c.get("/api/v1/model", headers=c.members[0]).json()["weights_b64"])
    return c


def play(c, pushes):
    rnd = c.get("/api/v1/me", headers=c.members[0]).json()["round"]
    for h, p in zip(c.members, pushes):
        d = {k: np.full_like(v, p if k == KEY else 0) for k, v in c.ref.items()}
        c.post("/api/v1/update", headers=h, json={"round": rnd, "n_samples": 100, "delta_b64": M.pack(d)}).raise_for_status()
    return c.get(f"/api/admin/domains/{DOM}", headers=c.admin).json()["history"][-1]


def flags(rec):
    return [x["flags"] for x in sorted(rec["clients"], key=lambda x: x["company_id"])]


def test_round_is_published_without_the_company_that_broke_it(tmp_path):
    c = host(tmp_path, 3, size_limit=0)
    r = play(c, [.001, .001, .3])
    assert r["gate"]["accepted"] and r["gate"]["excluded"] == "site-2"
    assert [round(x["weight"], 3) for x in r["clients"]] == [.5, .5, 0]
    assert "left out by the gate" in flags(r)[2] and r["published_validation_auc"] == pytest.approx(.899)
    w = M.unpack(c.get("/api/v1/model", headers=c.members[0]).json()["weights_b64"])
    assert np.allclose(w[KEY] - c.ref[KEY], .001, atol=1e-6)
    ev = c.get("/api/admin/overview", headers=c.admin).json()["events"]
    assert any("WITHOUT Site 2" in e["msg"] for e in ev)


def test_no_retry_when_switched_off_or_with_two_companies(tmp_path):
    r = play(host(tmp_path / "a", 3, size_limit=0, gate_recover=False), [.001, .001, .3])
    assert not r["gate"]["accepted"] and r["gate"]["excluded"] is None
    r = play(host(tmp_path / "b", 2, size_limit=0), [.001, .3])
    assert not r["gate"]["accepted"]


def test_two_bad_updates_keep_the_previous_model(tmp_path):
    c = host(tmp_path, 4, size_limit=0)
    r = play(c, [.001, .001, .3, .3])
    assert not r["gate"]["accepted"] and r["gate"]["excluded"] is None
    assert np.array_equal(M.unpack(c.get("/api/v1/model", headers=c.members[0]).json()["weights_b64"])[KEY], c.ref[KEY])


def test_oversized_update_is_shrunk_to_three_times_the_median(tmp_path):
    c = host(tmp_path, 3, gate=False)
    r = play(c, [.001, .001, 1.0])
    assert "shrunk to the size limit" in flags(r)[2] and not flags(r)[0]
    w = M.unpack(c.get("/api/v1/model", headers=c.members[0]).json()["weights_b64"])
    assert np.allclose(w[KEY] - c.ref[KEY], (.001 + .001 + .003) / 3, atol=1e-6)
    assert not any(flags(play(c, [.001, .001, .002])))            # ordinary differences are left alone


def test_size_limit_setting_is_checked(tmp_path):
    c = host(tmp_path, 2)
    url = f"/api/admin/domains/{DOM}/config"
    assert c.post(url, headers=c.admin, json={"size_limit": .5}).status_code == 400
    assert c.post(url, headers=c.admin, json={"size_limit": 0, "gate_recover": False}).json()["gate_recover"] is False


def test_leave_one_out_picks_the_best_passing_merge():
    v = {("b", "c"): .80, ("a", "c"): .93, ("a", "b"): .91}
    got = leave_one_out(["a", "b", "c"], tuple, lambda w: {"auc": v[w]}, best=.9, tolerance=.005)
    assert got[0] == "b" and got[2]["auc"] == .93
    assert leave_one_out(["a", "b"], tuple, lambda w: {"auc": 1.}, .9, .005) is None
