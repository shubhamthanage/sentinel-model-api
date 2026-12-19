"""Tests use a tiny synthetic model with the same 35 feature names as the real one, so they run anywhere."""
import json

import numpy as np
import pytest
import xgboost as xgb
from fastapi.testclient import TestClient

REQUIRED = ["amount_to_avg_ratio", "is_new_device", "customer_merchant_distance_km", "is_night",
            "txn_count_last_1h", "txn_amount_last_24h_paise"]
EXTRA = ["is_new_city", "hour_of_day", "has_recent_failures", "is_new_account", "distinct_customers_per_device_7d",
         "combined_risk_flags", "mcc_target_encoded_rate", "missing_customer_location", "missing_device", "cold_start",
         "log_amount", "customer_age", "account_age", "previous_transactions", "failed_transactions"]
CHANNELS = ["card", "net_banking", "UPI", "wallet"]
CATEGORIES = ["education", "electronics", "food", "gaming", "gift_cards", "grocery", "healthcare", "other",
              "quick_commerce", "travel"]
FEATURES = REQUIRED + EXTRA + [f"payment_channel_{c}" for c in CHANNELS] + [f"merchant_category_{c}" for c in CATEGORIES]

PAYLOAD = {
    "transaction_id": "TX_TEST_1", "transaction_amount": 24697.12, "payment_channel": "UPI",
    "merchant_category": "electronics", "amount_to_avg_ratio": 28.2969, "is_new_device": False,
    "customer_merchant_distance_km": None, "is_new_city": None, "is_night": True, "hour_of_day": 0,
    "has_recent_failures": True, "is_new_account": False, "txn_count_last_1h": 6,
    "txn_amount_last_24h_paise": 1088497, "distinct_customers_per_device_7d": 1.0, "combined_risk_flags": 2,
    "mcc_target_encoded_rate": 0.01504543, "missing_customer_location": True, "missing_device": False,
    "cold_start": False, "customer_age": 40, "account_age": 653, "previous_transactions": 14,
    "failed_transactions": 4}


@pytest.fixture(scope="session")
def model_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    rng = np.random.default_rng(0)
    X = rng.random((600, len(FEATURES)))
    X[rng.random(X.shape) < 0.05] = np.nan                      # some missing values, like the real data
    y = (X[:, 0] > 0.7).astype(int)
    b = xgb.train({"objective": "binary:logistic", "max_depth": 3, "seed": 0}, xgb.DMatrix(X, y, feature_names=FEATURES), 20)
    b.save_model(str(d / "model.json"))
    (d / "metrics.json").write_text(json.dumps({"features": FEATURES, "threshold": 0.05, "created_at": "test"}))
    return d


@pytest.fixture()
def client(model_files, monkeypatch):
    from app import config
    from app.main import app
    monkeypatch.setattr(config, "MODEL_PATH", model_files / "model.json")
    monkeypatch.setattr(config, "METRICS_PATH", model_files / "metrics.json")
    monkeypatch.setattr(config, "BLOCK_THRESHOLD", 0.60)
    with TestClient(app) as c:
        yield c
