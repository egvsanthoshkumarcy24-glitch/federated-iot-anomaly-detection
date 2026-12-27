"""Secure aggregation: the host reads the sum and nothing else. Runs without any downloaded dataset."""
import sys
import time
from pathlib import Path
from threading import Thread

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fedplatform import company_app  # noqa: E402
from fedplatform import model as M  # noqa: E402
from fedplatform import secure as SEC  # noqa: E402
from fedplatform.client import HostClient, Workspace, send_securely  # noqa: E402
from fedplatform.server import create_app  # noqa: E402
from tests.test_platform_fixes import DOM, company_folder  # noqa: E402

R = np.random.default_rng(0)


def people(tmp_path, n):
    keys = {}
    for i in range(n):
        d = tmp_path / f"k{i}"
        d.mkdir()
        keys[f"c{i}"] = SEC.load_key(d)
    return keys, [{"company_id": c, "name": c, "public_key": SEC.public_key(k)} for c, k in keys.items()]


def test_masks_cancel_and_the_weighted_average_is_right(tmp_path):
    keys, group = people(tmp_path, 4)
    ctx = SEC.context("f", DOM, 0, 1, group)
    ds = [{"a": R.normal(size=(5, 3)).astype(np.float32), "b": R.normal(size=7).astype(np.float32)} for _ in keys]
    rows, auc = [10, 500, 90000, 7], [.8, .9, .7, None]
    parts = [SEC.mask(SEC.pack_update(d, n, 30000, 25., a, a and a + .01), keys[g["company_id"]], g["company_id"], group, ctx)
             for d, n, a, g in zip(ds, rows, auc, group)]
    got = SEC.unpack_sum(parts, {k: v.shape for k, v in ds[0].items()})
    w = np.minimum(rows, 30000) / np.minimum(rows, 30000).sum()
    for k in ds[0]:
        assert np.allclose(got["delta"][k], sum(a * d[k] for a, d in zip(w, ds)), atol=1e-5)
    assert got["rows"] == 30517 and got["auc_before"] == pytest.approx((10 * .8 + 500 * .9 + 30000 * .7) / 30510, abs=1e-6)


def test_a_single_or_partial_view_looks_random(tmp_path):
    keys, group = people(tmp_path, 3)
    ctx, zero = SEC.context("f", DOM, 0, 1, group), np.zeros(20000)
    p = [SEC.mask(zero, keys[g["company_id"]], g["company_id"], group, ctx) for g in group]
    for view in (p[0], p[1], p[2], p[0] + p[1], p[1] + p[2]):          # one missing company keeps the rest hidden
        u = view.astype(np.float64) / 2 ** 64
        assert abs(u.mean() - .5) < .01 and abs(u.std() - 12 ** -.5) < .01 and len(np.unique(view)) == len(view)
    assert not (p[0] + p[1] + p[2]).any()
    other = SEC.mask(zero, keys["c0"], "c0", group, SEC.context("f", DOM, 0, 2, group))
    assert not np.array_equal(other, p[0])                              # a restart uses new masks


def test_company_refuses_small_groups_and_a_swapped_key(tmp_path):
    keys, group = people(tmp_path, 3)
    with pytest.raises(ValueError, match="at least 3"):
        SEC.mask(np.zeros(3), keys["c0"], "c0", group[:2], b"x")
    with pytest.raises(ValueError, match="different key"):
        SEC.mask(np.zeros(3), keys["c0"], "c0", [{**group[0], "public_key": SEC.public_key(SEC.X25519PrivateKey.generate())}, *group[1:]], b"x")


def test_update_is_clipped_and_rows_are_capped_by_the_company():
    v = SEC.pack_update({"a": np.full(4, 100., np.float32)}, 10 ** 6, 30000, 25., None, None)
    assert np.linalg.norm(v[:4]) == pytest.approx(25 * 30000) and v[4] == 30000 and not v[5:].any()


@pytest.fixture
def host(tmp_path):
    c = TestClient(create_app(tmp_path / "host", admin_password="pw", base_dir=tmp_path / "nobase", validator=None,
                              cfg_override={DOM: {"min_clients": 2, "secure": True}}))
    c.dir = tmp_path / "host"
    c.adm = {"Authorization": "Bearer " + c.post("/api/admin/login", json={"password": "pw"}).json()["token"]}
    c.pw = {i: c.post("/api/admin/companies", json={"name": i, "domain": DOM, "company_id": i}, headers=c.adm).json()["password"]
            for i in ("site-a", "site-b", "site-c", "site-d")}
    return c


def member(host, tmp_path, cid):
    hc, ws = HostClient("http://host", http=host), Workspace(company_folder(tmp_path, cid))
    hc.login(cid, host.pw[cid])
    ws.info["company_id"] = cid
    ws.prepare()
    return ws, hc


def wait(cond, seconds=8):
    t = time.time()
    while not cond():
        if time.time() - t > seconds:
            raise TimeoutError
        time.sleep(.02)


def test_round_through_the_host_and_restart_without_a_missing_company(host, tmp_path):
    team = {c: member(host, tmp_path, c) for c in host.pw}
    g = team["site-a"][1].model()
    assert g["secure"] and host.get("/api/v1/me", headers=team["site-a"][1]._h()).json()["min_clients"] == 3    # never below three
    deltas = {c: {k: np.full_like(v, i + 1) * 1e-3 for k, v in g["weights"].items()} for i, c in enumerate(team)}
    gone = team["site-c"][1]                                     # joins, then never sends
    gone.secure_join(0, SEC.public_key(SEC.load_key(team["site-c"][0].dir)))
    out = {}

    def go(c):
        out[c] = send_securely(team[c][0], team[c][1], g, deltas[c], .8, .9, poll=.02)
    ts = [Thread(target=go, args=(c,)) for c in ("site-a", "site-b")]
    [t.start() for t in ts]
    det = lambda: host.get(f"/api/admin/domains/{DOM}", headers=host.adm).json()  # noqa: E731
    wait(lambda: sum(bool(x["sent"]) for x in det()["pending"]) == 2)
    assert det()["round"] == 0 and all(x["update_norm"] is None and x["n_samples"] is None for x in det()["pending"])
    assert host.post(f"/api/admin/domains/{DOM}/aggregate", headers=host.adm).status_code == 409
    assert host.post(f"/api/admin/domains/{DOM}/secure/restart", headers=host.adm).json()["missing"] == ["site-c"]
    ts.append(Thread(target=go, args=("site-d",)))
    ts[-1].start()
    [t.join(20) for t in ts]
    assert out == {"site-a": True, "site-b": True, "site-d": True}
    d = det()
    w = team["site-a"][1].model()["weights"]
    assert d["round"] == 1 and all(np.allclose(w[k] - g["weights"][k], (1 + 2 + 4) / 3 * 1e-3, atol=1e-6) for k in w)
    r = d["history"][-1]
    assert r["secure"] and r["total_samples"] == 2400 and r["auc_before"] == pytest.approx(.8) and r["auc_after"] == pytest.approx(.9)
    assert all(c["update_norm"] is None and c["metrics_after"] is None for c in r["clients"])
    assert not (host.dir / "pending").exists()                   # no individual update was ever written


def test_plain_updates_and_changes_in_the_middle_are_refused(host, tmp_path):
    ws, hc = member(host, tmp_path, "site-a")
    g = hc.model()
    zero = M.pack(M.delta(g["weights"], g["weights"]))
    assert host.post("/api/v1/update", headers=hc._h(), json={"round": 0, "n_samples": 5, "delta_b64": zero}).status_code == 409
    hc.secure_join(0, SEC.public_key(SEC.load_key(ws.dir)))
    url = f"/api/admin/domains/{DOM}/config"
    assert host.post(url, headers=host.adm, json={"secure": False}).status_code == 409
    assert host.post("/api/v1/secure/join", headers=hc._h(), json={"round": 0, "public_key": "x"}).status_code == 400
    r = host.post("/api/v1/secure/update", headers=hc._h(), json={"round": 0, "attempt": 1, "masked_b64": ""})
    assert r.status_code == 409                                  # the group is not complete


def test_garbage_in_the_sum_keeps_the_previous_model(host, tmp_path):
    team = {c: member(host, tmp_path, c) for c in ("site-a", "site-b", "site-c")}
    g = team["site-a"][1].model()
    n = sum(v.size for v in g["weights"].values()) + SEC.EXTRA
    for ws, hc in team.values():
        st = hc.secure_join(0, SEC.public_key(SEC.load_key(ws.dir)))
    for i, (_, hc) in enumerate(team.values()):
        hc.secure_update(0, st["attempt"], SEC.encode(np.random.default_rng(i).integers(0, 2 ** 63, n, dtype=np.uint64)))
    g1 = team["site-a"][1].model()
    assert g1["round"] == 1 and not g1["last_round_gate"]["accepted"]
    assert all(np.array_equal(g["weights"][k], g1["weights"][k]) for k in g["weights"])


def portals(host, tmp_path, monkeypatch, ids):
    monkeypatch.setattr(company_app, "AUTO_POLL", .05)
    monkeypatch.setattr(company_app, "AUTO_GAP", .05)
    monkeypatch.setattr(company_app.autotune, "candidates", lambda rec: [{k: rec[k] for k in ("epochs", "lr", "mu")}])
    out = []
    for c in ids:
        d = company_folder(tmp_path, c)
        (d / "company.json").write_text((d / "company.json").read_text().replace("Site A", c))
        out.append(TestClient(company_app.create_company_app(d, http=host)))
        sign_in(out[-1], host, c)
    return out


def sign_in(p, host, c):
    p.post("/api/login", json={"server": "http://host", "company_id": c, "password": host.pw[c]}).raise_for_status()


def state(p):
    return p.get("/api/state").json()


def test_three_portals_on_autopilot(host, tmp_path, monkeypatch):
    ps = portals(host, tmp_path, monkeypatch, ("site-a", "site-b", "site-c"))
    for p in ps:
        p.post("/api/autopilot", json={"enabled": True}).raise_for_status()
    wait(lambda: state(ps[0])["me"]["round"] >= 2, 40)
    for p in ps:
        p.post("/api/autopilot", json={"enabled": False})
    s = state(ps[0])
    assert not s["auto"]["error"] and s["log"][0]["server"]["secure"]


@pytest.mark.parametrize("what", ["second sign-in", "sign-out", "restart"])
def test_group_is_not_left_waiting_when_a_portal_is_interrupted(host, tmp_path, monkeypatch, what):
    ids = ("site-a", "site-b", "site-c")
    ps = portals(host, tmp_path, monkeypatch, ids)
    for p in ps[:2]:
        p.post("/api/autopilot", json={"enabled": True}).raise_for_status()
    wait(lambda: state(ps[0])["me"]["pending"] == 2 and (state(ps[0])["secure"] or {}).get("stage") == "waiting", 40)
    if what == "sign-out":
        ps[0].post("/api/logout")
        time.sleep(.3)
    if what == "restart":
        ps[0].post("/api/logout")                               # the old process is gone; a new one opens the same folder
        ps[0] = TestClient(company_app.create_company_app(tmp_path / "companies" / "site-a", http=host))
    sign_in(ps[0], host, "site-a")
    if what != "second sign-in":
        ps[0].post("/api/autopilot", json={"enabled": True}).raise_for_status()
    ps[2].post("/api/autopilot", json={"enabled": True, "rounds": 1}).raise_for_status()
    wait(lambda: state(ps[2])["me"]["round"] >= 1, 40)
    for p in ps:
        p.post("/api/autopilot", json={"enabled": False})
