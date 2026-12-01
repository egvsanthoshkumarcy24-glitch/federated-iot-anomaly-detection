from io import BytesIO

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo_app import app

client = TestClient(app)


def synthetic_csv(seed: int, rows: int = 300):
    rng = np.random.default_rng(seed)
    features = {f"f{i}": rng.normal(size=rows) for i in range(115)}
    df = pd.DataFrame(features)
    df["label"] = np.array([0] * 200 + [1] * 100)
    df["attack_category"] = np.where(df["label"] == 1, "demo_attack", "benign")
    buf = BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return buf


def test_demo_status_reset_and_training():
    reset = client.post("/api/reset")
    assert reset.status_code == 200

    for company, seed in (("A", 1), ("B", 2), ("C", 3)):
        response = client.post(
            f"/api/upload/{company}?sample_cap=300",
            files={"file": (f"company_{company}.csv", synthetic_csv(seed), "text/csv")},
        )
        assert response.status_code == 200

    status = client.get("/api/status")
    assert status.status_code == 200
    body = status.json()
    assert set(body["companies"] ) == {"A", "B", "C"}

    run = client.post("/api/train", json={
        "seed": 42,
        "rounds": 1,
        "local_epochs": 1,
        "epochs": 2,
        "sample_cap": 300,
        "hidden_dim": 32,
        "latent_dim": 8,
        "learning_rate": 0.001,
    })
    assert run.status_code == 200
    payload = run.json()
    assert payload["rounds"] == 1
    assert len(payload["company_results"] ) == 3
    assert payload["round_logs"][0]["participating_clients"] == 3
    assert set(payload["round_logs"][0]["clients"]) == {"A", "B", "C"}
    assert payload["round_logs"][0]["server_aggregate"]["weighted_by"] == "number of benign training rows"
    assert payload["round_logs"][0]["redistribution"]["global_model_sent_to"] == ["A", "B", "C"]
    assert all(r["threshold_source"] == "benign_99_percentile" for r in payload["company_results"])


def test_run_history_and_company_history():
    client.post("/api/reset")
    for company, seed in (("A", 1), ("B", 2)):
        response = client.post(
            f"/api/upload/{company}?sample_cap=300",
            files={"file": (f"company_{company}.csv", synthetic_csv(seed), "text/csv")},
        )
        assert response.status_code == 200
    run = client.post("/api/train", json={"seed": 42, "rounds": 1, "local_epochs": 1, "hidden_dim": 32, "latent_dim": 8})
    assert run.status_code == 200
    history = client.get("/api/history")
    assert history.status_code == 200
    assert len(history.json()["runs"]) >= 1
    company_history = client.get("/api/company/A/status")
    assert company_history.status_code == 200
    assert len(company_history.json()["run_history"]) >= 1


def test_demo_requires_two_companies():
    client.post("/api/reset")
    response = client.post("/api/train", json={"seed": 42, "rounds": 1})
    assert response.status_code == 400


def test_separate_company_pages_and_status():
    client.post("/api/reset")
    for company in ("A", "B", "C"):
        page = client.get(f"/company/{company}")
        assert page.status_code == 200
        assert "Company Local Node" in page.text
        status = client.get(f"/api/company/{company}/status")
        assert status.status_code == 200
        assert status.json()["company"] == company
    assert client.get("/company/Z").status_code == 404
