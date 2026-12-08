"""Host (coordinator) API, FedAvg arithmetic, validation, auth, isolation, persistence; company portal flow."""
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
from fedplatform.datasets import Prepared, company_dir, drop_test_duplicates_of_train, summarise  # noqa: E402
from fedplatform.registry import DOMAINS, check_disjoint, company_index  # noqa: E402
from fedplatform.server import create_app  # noqa: E402

DOM = "industrial_pumps"


@pytest.fixture
def host(tmp_path):
    app = create_app(tmp_path / "host", admin_password="pw", base_dir=tmp_path / "nobase",
                     cfg_override={DOM: {"min_clients": 2}}, validator=None)
    c = TestClient(app)
    tok = c.post("/api/admin/login", json={"password": "pw"}).json()["token"]
    c.admin = {"Authorization": f"Bearer {tok}"}
    c.tmp = tmp_path
    return c


def register(c, name, domain=DOM):
    r = c.post("/api/admin/companies", json={"name": name, "domain": domain}, headers=c.admin)
    assert r.status_code == 200, r.text
    j = r.json()
    tok = c.post("/api/v1/login", json={"company_id": j["company_id"], "password": j["password"]}).json()["token"]
    return j["company_id"], {"Authorization": f"Bearer {tok}"}


def fetch(c, h):
    j = c.get("/api/v1/model", headers=h).json()
    return j, M.unpack(j["weights_b64"])


def send(c, h, rnd, delta, n=100, **kw):
    return c.post("/api/v1/update", headers=h, json={"round": rnd, "n_samples": n, "delta_b64": M.pack(delta), **kw})


def test_registry_entities_are_disjoint_and_companies_unique():
    check_disjoint()
    idx = company_index()
    assert len(idx) == sum(len(d["companies"]) for d in DOMAINS.values())


def test_login_required_and_wrong_password(host):
    assert host.get("/api/v1/model").status_code == 401
    assert host.post("/api/v1/login", json={"company_id": "nope", "password": "x"}).status_code == 401
    assert host.get("/api/admin/overview").status_code == 401
    assert host.post("/api/admin/login", json={"password": "wrong"}).status_code == 401
    cid, h = register(host, "A")
    assert host.get("/api/admin/overview", headers=h).status_code == 401   # company token is not a host token


def test_round0_is_domain_model_and_fedavg_is_sample_weighted(host):
    a, ha = register(host, "A")
    b, hb = register(host, "B")
    info, w = fetch(host, ha)
    assert info["round"] == 0 and info["domain"] == DOM
    da = {k: np.full_like(v, 0.01) for k, v in w.items()}
    db = {k: np.full_like(v, -0.02) for k, v in w.items()}
    r1 = send(host, ha, 0, da, n=300, metrics_before={"auc": 0.8}, metrics_after={"auc": 0.9}).json()
    assert r1["accepted"] and not r1["aggregated"]
    r2 = send(host, hb, 0, db, n=100, metrics_before={"auc": 0.6}, metrics_after={"auc": 0.7}).json()
    assert r2["aggregated"] and r2["new_round"] == 1
    info1, w1 = fetch(host, ha)
    k = next(iter(w))
    assert np.allclose(w1[k] - w[k], 0.75 * 0.01 + 0.25 * -0.02, atol=1e-6)
    d = host.get(f"/api/admin/domains/{DOM}", headers=host.admin).json()
    rec = d["history"][0]
    assert abs(rec["auc_before"] - (0.75 * 0.8 + 0.25 * 0.6)) < 1e-9
    assert {c["company_id"] for c in rec["clients"]} == {a, b}
    assert len(rec["pairwise_cos"]) == 2 and rec["pairwise_cos"][0][1] < 0   # opposite updates


def test_update_validation(host):
    _, h = register(host, "A")
    _, w = fetch(host, h)
    zero = {k: np.zeros_like(v) for k, v in w.items()}
    assert send(host, h, 5, zero).status_code == 409                                    # stale round
    bad = dict(zero); k = next(iter(bad)); bad[k] = np.zeros((3, 3), np.float32)
    assert send(host, h, 0, bad).status_code == 400                                     # wrong shape
    nan = {k: v.copy() for k, v in zero.items()}; nan[k][...] = np.nan
    assert send(host, h, 0, nan).status_code == 400                                     # non-finite
    assert send(host, h, 0, zero, n=0).status_code == 400                               # no samples
    assert host.post("/api/v1/update", headers=h, json={"round": 0, "n_samples": 1, "delta_b64": "xx"}).status_code == 400
    assert send(host, h, 0, zero).status_code == 200
    assert send(host, h, 0, zero).status_code == 409                                    # duplicate


def test_clipping_and_flags(host):
    host.post(f"/api/admin/domains/{DOM}/config", json={"max_update_norm": 1.0}, headers=host.admin)
    _, ha = register(host, "A")
    _, hb = register(host, "B")
    _, w = fetch(host, ha)
    big = {k: np.full_like(v, 5.0) for k, v in w.items()}
    r = send(host, ha, 0, big).json()
    assert r["clipped"]
    send(host, hb, 0, {k: -v for k, v in big.items()})
    rec = host.get(f"/api/admin/domains/{DOM}", headers=host.admin).json()["history"][0]
    assert all("clipped" in c["flags"] for c in rec["clients"])
    assert rec["global_step_norm"] < 1e-5   # equal-norm opposite clipped updates cancel


def test_domains_are_isolated(host):
    _, hp = register(host, "Pump", DOM)
    _, he = register(host, "Ecg", "healthcare_ecg")
    ip, wp = fetch(host, hp)
    ie, we = fetch(host, he)
    assert ip["domain"] != ie["domain"]
    assert wp["enc.0.weight"].shape[1] != we["enc.0.weight"].shape[1]   # different feature schemas
    assert send(host, he, 0, {k: np.zeros_like(v) for k, v in wp.items()}).status_code == 400


def test_force_aggregate_disable_and_restart_persistence(host, tmp_path):
    a, ha = register(host, "A")
    _, w = fetch(host, ha)
    send(host, ha, 0, {k: np.full_like(v, 0.001) for k, v in w.items()})
    r = host.post(f"/api/admin/domains/{DOM}/aggregate", headers=host.admin).json()
    assert r["round"] == 1 and r["forced"]
    host.post(f"/api/admin/companies/{a}/toggle", headers=host.admin)
    assert host.get("/api/v1/model", headers=ha).status_code == 403
    app2 = create_app(tmp_path / "host", admin_password="pw", base_dir=tmp_path / "nobase", validator=None)
    c2 = TestClient(app2)
    tok = c2.post("/api/admin/login", json={"password": "pw"}).json()["token"]
    ov = c2.get("/api/admin/overview", headers={"Authorization": f"Bearer {tok}"}).json()
    assert ov["domains"][DOM]["round"] == 1
    assert ov["companies"][0]["disabled"] is True


def test_pending_updates_survive_host_restart(host, tmp_path):
    a, ha = register(host, "A")
    b, hb = register(host, "B")
    _, w = fetch(host, ha)
    assert send(host, ha, 0, {k: np.full_like(v, 0.01) for k, v in w.items()}).json()["pending"] == 1
    app2 = create_app(tmp_path / "host", admin_password="pw", base_dir=tmp_path / "nobase",
                      cfg_override={DOM: {"min_clients": 2}}, validator=None)
    c2 = TestClient(app2)
    tok = c2.post("/api/v1/login", json={"company_id": b, "password": "x"})
    assert tok.status_code == 401
    adm = {"Authorization": "Bearer " + c2.post("/api/admin/login", json={"password": "pw"}).json()["token"]}
    assert c2.get(f"/api/admin/domains/{DOM}", headers=adm).json()["pending"][0]["company_id"] == a
    pw = c2.post(f"/api/admin/companies/{b}/reset-password", headers=adm).json()["password"]
    hb2 = {"Authorization": "Bearer " + c2.post("/api/v1/login", json={"company_id": b, "password": pw}).json()["token"]}
    r = send(c2, hb2, 0, {k: np.full_like(v, 0.03) for k, v in w.items()}).json()
    assert r["aggregated"] and r["new_round"] == 1               # A's pre-restart update counted
    _, w1 = fetch(c2, hb2)
    k = next(iter(w))
    assert np.allclose(w1[k] - w[k], 0.02, atol=1e-6)             # mean of 0.01 and 0.03
    assert not list((tmp_path / "host" / "pending").rglob("*.npz"))


class FakeValidator:
    """Validation AUC = 0.9 - |mean of the first weight tensor - base mean|: moving the model hurts."""
    def __init__(self):
        self.ref = None

    def __call__(self, domain, w):
        k = sorted(w)[0]
        m = float(w[k].mean())
        self.ref = m if self.ref is None else self.ref
        return {"auc": 0.9 - abs(m - self.ref), "pr_auc": 0.5, "rows": 10, "anomalies": 2}


def gated_host(tmp_path, tol=0.005):
    app = create_app(tmp_path / "gh", admin_password="pw", base_dir=tmp_path / "nobase",
                     cfg_override={DOM: {"min_clients": 1, "gate_tolerance": tol}}, validator=FakeValidator())
    c = TestClient(app)
    c.admin = {"Authorization": "Bearer " + c.post("/api/admin/login", json={"password": "pw"}).json()["token"]}
    return c


def test_validation_gate_accepts_small_and_rejects_harmful_updates(tmp_path):
    c = gated_host(tmp_path)
    _, h = register(c, "A")
    j, w = fetch(c, h)
    k = sorted(w)[0]
    # small step: AUC drops 0.001 < tolerance -> published
    send(c, h, 0, {kk: (np.full_like(v, 0.001) if kk == k else np.zeros_like(v)) for kk, v in w.items()})
    d = c.get(f"/api/admin/domains/{DOM}", headers=c.admin).json()
    assert d["round"] == 1 and d["history"][-1]["gate"]["accepted"]
    _, w1 = fetch(c, h)
    assert np.allclose(w1[k], w[k] + 0.001)
    # harmful step: AUC drops 0.05 -> rejected, round advances, previous weights kept, candidate kept for audit
    send(c, h, 1, {kk: (np.full_like(v, 0.05) if kk == k else np.zeros_like(v)) for kk, v in w.items()})
    d = c.get(f"/api/admin/domains/{DOM}", headers=c.admin).json()
    g = d["history"][-1]["gate"]
    assert d["round"] == 2 and not g["accepted"] and "rejected" in g["reason"]
    _, w2 = fetch(c, h)
    assert np.allclose(w2[k], w1[k])
    assert (tmp_path / "gh" / "models" / f"{DOM}_round0002_rejected.npz").exists()
    assert d["history"][-1]["published_validation_auc"] == pytest.approx(d["history"][-2]["published_validation_auc"])
    assert any(e["kind"] == "gate" for e in d["events"])
    # gate off: the same harmful step is published (AUC still recorded)
    c.post(f"/api/admin/domains/{DOM}/config", headers=c.admin, json={"gate": False}).raise_for_status()
    send(c, h, 2, {kk: (np.full_like(v, 0.05) if kk == k else np.zeros_like(v)) for kk, v in w.items()})
    d = c.get(f"/api/admin/domains/{DOM}", headers=c.admin).json()
    assert d["history"][-1]["gate"]["accepted"] and not d["history"][-1]["gate"]["enabled"]
    assert d["history"][-1]["gate"]["candidate"]["auc"] < 0.86


def test_validation_gate_compares_with_best_so_far(tmp_path):
    """Steps that each lose less than the tolerance must not add up to a large loss."""
    c = gated_host(tmp_path, tol=0.005)
    _, h = register(c, "A")
    _, w = fetch(c, h)
    k = sorted(w)[0]
    acc = []
    for r in range(4):
        send(c, h, r, {kk: (np.full_like(v, 0.003) if kk == k else np.zeros_like(v)) for kk, v in w.items()})
        acc.append(c.get(f"/api/admin/domains/{DOM}", headers=c.admin).json()["history"][-1]["gate"]["accepted"])
    assert acc[0] is True and not all(acc)          # 0.003 ok, 0.006 cumulative > 0.005 -> rejected


def test_platform_validator_on_real_data():
    from fedplatform.datasets import platform_dir
    from fedplatform.gate import PlatformValidator
    if not (platform_dir(DOM) / "prepared.npz").exists() or not (ROOT / "models" / "base" / f"{DOM}.npz").exists():
        pytest.skip("platform data / base model not available")
    with np.load(ROOT / "models" / "base" / f"{DOM}.npz") as z:
        w = {k: z[k] for k in z.files}
    r = PlatformValidator()(DOM, w)
    assert 0.8 < r["auc"] <= 1.0 and r["anomalies"] > 0     # the shipped base model scored ~0.87 here


def test_host_stores_no_company_data(host):
    _, h = register(host, "A")
    _, w = fetch(host, h)
    send(host, h, 0, {k: np.zeros_like(v) for k, v in w.items()}, n=123)
    files = sorted(p.relative_to(host.tmp / "host").as_posix() for p in (host.tmp / "host").rglob("*") if p.is_file())
    # state, model weights, and the pending update (weight delta + its upload metadata) - nothing else
    assert all(f == "state.json" or f.endswith(".npz") or (f.startswith("pending/") and f.endswith(".json"))
               for f in files), files
    state = json.loads((host.tmp / "host" / "state.json").read_text())
    assert "123" not in json.dumps(state["companies"])          # no per-company payload stored on the account
    assert not any("pw" == k for c in state["companies"].values() for k in c)   # only a salted hash


def test_summarise_and_duplicate_removal():
    w = np.random.default_rng(0).normal(size=(5, 20, 3))
    assert summarise(w).shape == (5, 18)
    x = np.arange(12, dtype=np.float32).reshape(6, 2)
    p = Prepared(x[:3], x[3:4], x_test=np.concatenate([x[:2], x[4:]]), y_test=np.array([0, 1, 0, 1]),
                 cat_test=np.array(["normal", "a", "normal", "a"]), ent_test=np.array(["e"] * 4))
    assert drop_test_duplicates_of_train(p) == 2 and len(p.x_test) == 2


@pytest.mark.skipif(not (company_dir("aquaflow-plant1") / "company.json").exists(), reason="run scripts/setup_data.py")
def test_company_portal_end_to_end(tmp_path):
    from fedplatform.company_app import create_company_app
    app = create_app(tmp_path / "host", admin_password="pw", cfg_override={DOM: {"min_clients": 1}}, validator=None)
    host = TestClient(app)
    tok = host.post("/api/admin/login", json={"password": "pw"}).json()["token"]
    pw = host.post("/api/admin/companies", json={"name": "AquaFlow Plant 1", "domain": DOM, "company_id": "aquaflow-plant1"},
                   headers={"Authorization": f"Bearer {tok}"}).json()["password"]
    portal = TestClient(create_company_app(company_dir("aquaflow-plant1"), http=host))

    def wait():
        for _ in range(600):
            j = portal.get("/api/state").json()["job"]
            if j and j["status"] != "running":
                assert j["status"] == "done", j["error"]
                return
            time.sleep(0.05)
        raise TimeoutError
    assert portal.post("/api/train", json={}).status_code == 409                     # must log in / download first
    assert portal.post("/api/login", json={"server": "x", "company_id": "aquaflow-plant1", "password": "bad"}).status_code == 401
    me = portal.post("/api/login", json={"server": "x", "company_id": "aquaflow-plant1", "password": pw}).json()
    assert me["domain"] == DOM and me["round"] == 0
    portal.post("/api/data/prepare"); wait()
    portal.post("/api/model/download"); wait()
    st = portal.get("/api/state").json()
    assert st["before"]["auc"] > 0.5 and "roc" in st["before"]
    portal.post("/api/train", json={"epochs": 2}); wait()
    st = portal.get("/api/state").json()
    assert len(st["job"]["progress"]) == 2 and st["trained"]["after"]["auc"] > 0.5
    res = portal.post("/api/upload").json()
    assert res["aggregated"] and res["new_round"] == 1
    assert portal.post("/api/upload").status_code == 409
