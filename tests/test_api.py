import copy

import pytest

from tests.conftest import FEATURES, PAYLOAD


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["features"] == len(FEATURES) == 35
    assert r["review_threshold"] == 0.05 and r["block_threshold"] == 0.60


def test_predict_shape_and_reason_codes(client):
    r = client.post("/predict", json=PAYLOAD)
    assert r.status_code == 200
    p = r.json()
    assert set(p) == {"transaction_id", "fraud_probability", "decision", "reason_codes", "review_threshold",
                      "block_threshold", "model_version"}
    assert 0.0 <= p["fraud_probability"] <= 1.0 and p["decision"] in {"ALLOW", "REVIEW", "BLOCK"}
    # worked example TX_0000095543: night, failures, 28x spike, 6 attempts in 1h, electronics
    assert p["reason_codes"] == ["R03_ODD_HOUR", "R04_FAILED_ATTEMPTS", "R05_AMOUNT_SPIKE", "R07_VELOCITY",
                                 "R08_HIGH_RISK_MCC"]
    assert "X-Process-Time-ms" in r.headers


@pytest.mark.parametrize("review,block,expected", [(0.0, 1.1, "REVIEW"), (1.1, 1.2, "ALLOW"), (0.0, 0.0, "BLOCK")])
def test_decision_bands(client, review, block, expected):
    from app.main import state
    state["svc"].review_threshold, state["svc"].block_threshold = review, block
    assert client.post("/predict", json=PAYLOAD).json()["decision"] == expected


def test_decision_is_consistent_with_score(client):
    p = client.post("/predict", json=PAYLOAD).json()
    exp = "BLOCK" if p["fraud_probability"] >= 0.6 else "REVIEW" if p["fraud_probability"] >= 0.05 else "ALLOW"
    assert p["decision"] == exp


def test_nulls_are_accepted_and_channel_is_case_insensitive(client):
    body = copy.deepcopy(PAYLOAD)
    body.update(is_new_device=None, amount_to_avg_ratio=None, payment_channel="upi")
    assert client.post("/predict", json=body).status_code == 200


def test_clean_transaction_has_no_codes(client):
    body = copy.deepcopy(PAYLOAD)
    body.update(is_night=False, has_recent_failures=False, amount_to_avg_ratio=1.0, txn_count_last_1h=0,
                merchant_category="food")
    assert client.post("/predict", json=body).json()["reason_codes"] == []


def test_geo_and_new_device_codes(client):
    body = copy.deepcopy(PAYLOAD)
    body.update(is_new_device=True, customer_merchant_distance_km=900.0, is_new_account=True)
    codes = client.post("/predict", json=body).json()["reason_codes"]
    assert {"R01_NEW_DEVICE", "R02_GEO_MISMATCH", "R06_NEW_ACCOUNT"} <= set(codes)


@pytest.mark.parametrize("change", [
    {"transaction_amount": -5}, {"transaction_amount": "abc"}, {"merchant_category": "jewellery"},
    {"payment_channel": "cheque"}, {"hour_of_day": 31}, {"txn_count_last_1h": -1},
])
def test_bad_input_rejected(client, change):
    body = {**PAYLOAD, **change}
    assert client.post("/predict", json=body).status_code == 422


def test_missing_field_rejected(client):
    body = copy.deepcopy(PAYLOAD)
    del body["is_night"]
    assert client.post("/predict", json=body).status_code == 422


def test_batch_of_100_ok_and_order_kept(client):
    txs = []
    for i in range(100):
        t = copy.deepcopy(PAYLOAD)
        t["transaction_id"] = f"TX_{i}"
        txs.append(t)
    r = client.post("/predict/batch", json={"transactions": txs})
    assert r.status_code == 200 and r.json()["count"] == 100
    assert [p["transaction_id"] for p in r.json()["predictions"]] == [f"TX_{i}" for i in range(100)]


def test_batch_matches_single(client):
    single = client.post("/predict", json=PAYLOAD).json()
    batch = client.post("/predict/batch", json={"transactions": [PAYLOAD]}).json()["predictions"][0]
    assert single == batch


def test_batch_limits(client):
    assert client.post("/predict/batch", json={"transactions": [PAYLOAD] * 101}).status_code == 422
    assert client.post("/predict/batch", json={"transactions": []}).status_code == 422


def test_startup_fails_clearly_without_model(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app import config
    from app.main import app
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "nope.json")
    monkeypatch.setattr(config, "METRICS_PATH", tmp_path / "nope2.json")
    with pytest.raises(FileNotFoundError, match="Task 4"):
        with TestClient(app):
            pass
