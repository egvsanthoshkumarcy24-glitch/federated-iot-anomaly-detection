"""One sign-in page, two roles: the platform owner gets the host console, a company only its own portal."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fedplatform import server  # noqa: E402
from fedplatform.company_app import create_company_app  # noqa: E402
from tests.test_platform_fixes import DOM, company_folder  # noqa: E402

URL = "http://127.0.0.1:8299"


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("FED_DEMO_PORTALS", '{"site-a": "%s"}' % URL)
    host = TestClient(server.create_app(tmp_path / "host", admin_password="pw", base_dir=tmp_path / "nobase", validator=None))
    adm = {"Authorization": "Bearer " + host.post("/api/admin/login", json={"password": "pw"}).json()["token"]}
    pw = {}
    for cid in ("site-a", "site-b"):
        pw[cid] = host.post("/api/admin/companies", json={"name": cid, "domain": DOM, "company_id": cid}, headers=adm).json()["password"]
    portal = lambda cid: TestClient(create_company_app(company_folder(tmp_path / cid, cid), http=host, portal_url="http://127.0.0.1:8300"))  # noqa: E731
    return host, adm, pw, portal


def sign_in(host, account, password):
    return host.post("/api/auth/login", json={"account": account, "password": password})


def test_account_decides_the_role(env):
    host, adm, pw, _ = env
    a = sign_in(host, "admin", "pw").json()
    assert a["role"] == "admin"
    assert host.get("/api/admin/overview", headers={"Authorization": "Bearer " + a["token"]}).status_code == 200
    c = sign_in(host, "site-a", pw["site-a"]).json()
    assert c["role"] == "company" and c["redirect"].startswith(URL + "/#handoff=") and "token" not in c
    assert sign_in(host, "site-b", pw["site-b"]).json()["redirect"] is None        # portal address not known yet
    for account, password in (("admin", "no"), ("site-a", "no"), ("site-a", "pw"), ("admin", pw["site-a"]), ("x", "x"), ("admin", "é")):
        r = sign_in(host, account, password)
        assert r.status_code == 401 and r.json()["detail"] == "wrong account id or password"


def test_admin_id_is_reserved(env):
    host, adm, *_ = env
    assert host.post("/api/admin/companies", json={"name": "X", "domain": DOM, "company_id": "Admin"}, headers=adm).status_code == 400
    assert host.post("/api/admin/companies", json={"name": "admin", "domain": DOM}, headers=adm).json()["company_id"] == "admin-2"


def test_handoff_opens_only_the_right_portal_once(env, monkeypatch):
    host, adm, pw, portal = env
    code = lambda: sign_in(host, "site-a", pw["site-a"]).json()["redirect"].split("handoff=")[1]  # noqa: E731
    a, b = portal("site-a"), portal("site-b")
    one = code()
    assert a.post("/api/handoff", json={"code": one}).json()["company_id"] == "site-a"
    assert a.get("/api/state").status_code == 200
    assert a.post("/api/handoff", json={"code": one}).status_code == 401           # used up
    assert b.post("/api/handoff", json={"code": code()}).status_code == 403         # another company's portal
    assert b.get("/api/state").status_code == 401
    late = code()
    monkeypatch.setattr(server.time, "time", lambda t=server.time.time() + 120: t)
    assert a.post("/api/handoff", json={"code": late}).status_code == 401           # expired


def test_portal_needs_its_own_account_and_session(env):
    host, adm, pw, portal = env
    a = portal("site-a")
    creds = {"server": "http://host", "company_id": "site-a", "password": pw["site-a"]}
    assert a.get("/api/state").status_code == 401 and a.post("/api/autopilot", json={"enabled": True}).status_code == 401
    assert a.get("/api/session").json()["signed_in"] is False
    assert a.post("/api/login", json={**creds, "company_id": "site-b", "password": pw["site-b"]}).status_code == 403
    assert a.post("/api/login", json={**creds, "company_id": "admin", "password": "pw"}).status_code == 401
    assert a.get("/api/state").status_code == 401
    r = a.post("/api/login", json=creds)
    assert r.status_code == 200 and "httponly" in r.headers["set-cookie"].lower()
    stranger = TestClient(a.app)                                                    # same portal, other browser
    assert a.get("/api/state").status_code == 200 and stranger.get("/api/state").status_code == 401
    a.post("/api/logout")
    assert a.get("/api/state").status_code == 401


def test_portal_address_is_learned_at_sign_in_and_must_be_local(env):
    host, adm, pw, portal = env
    b = portal("site-b")
    b.post("/api/login", json={"server": "http://host", "company_id": "site-b", "password": pw["site-b"]}).raise_for_status()
    assert sign_in(host, "site-b", pw["site-b"]).json()["redirect"].startswith("http://127.0.0.1:8300/#handoff=")
    host.post("/api/v1/login", json={"company_id": "site-b", "password": pw["site-b"], "portal_url": "http://evil.example"})
    assert sign_in(host, "site-b", pw["site-b"]).json()["redirect"].startswith("http://127.0.0.1:8300/")
