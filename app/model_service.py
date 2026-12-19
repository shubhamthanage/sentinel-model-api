"""Loads the Task 4 model once and turns transactions into scores, decisions and reason codes."""
import json
from pathlib import Path
from typing import List

import numpy as np
import xgboost as xgb

from app.schemas import Transaction

HIGH_RISK_MCC = {"electronics", "gaming", "gift_cards"}
BOOL_FIELDS = {"is_new_device", "is_new_city", "is_night", "has_recent_failures", "is_new_account",
               "missing_customer_location", "missing_device", "cold_start"}


def reason_codes(t: Transaction) -> List[str]:
    """Rule-based reason codes R01 to R08. These reproduce the dataset's own reason_codes column exactly."""
    out = []
    if t.is_new_device:
        out.append("R01_NEW_DEVICE")
    if t.is_new_city or (t.customer_merchant_distance_km is not None and t.customer_merchant_distance_km > 500):
        out.append("R02_GEO_MISMATCH")
    if t.is_night:
        out.append("R03_ODD_HOUR")
    if t.has_recent_failures:
        out.append("R04_FAILED_ATTEMPTS")
    if t.amount_to_avg_ratio is not None and t.amount_to_avg_ratio > 5:
        out.append("R05_AMOUNT_SPIKE")
    if t.is_new_account:
        out.append("R06_NEW_ACCOUNT")
    if t.txn_count_last_1h >= 4:
        out.append("R07_VELOCITY")
    if t.merchant_category in HIGH_RISK_MCC:
        out.append("R08_HIGH_RISK_MCC")
    return out


class ModelService:
    def __init__(self, model_path: Path, metrics_path: Path, block_threshold: float):
        if not Path(model_path).exists() or not Path(metrics_path).exists():
            raise FileNotFoundError(
                f"Model files not found ({model_path}, {metrics_path}). Copy models/sentinel_xgb_baseline.json and "
                "metrics.json from your Task 4 repo into this repo's models/ folder.")
        self.metrics = json.loads(Path(metrics_path).read_text())
        self.features: List[str] = self.metrics["features"]          # exact order the model was trained with
        self.review_threshold: float = float(self.metrics["threshold"])
        self.block_threshold = max(block_threshold, self.review_threshold)
        self.version = f"sentinel-xgb-baseline@{self.metrics.get('created_at', 'unknown')}"
        self.booster = xgb.Booster()
        self.booster.load_model(str(model_path))
        try:   # the JSON model file records which XGBoost version saved it
            self.saved_with = ".".join(str(x) for x in json.loads(Path(model_path).read_text())["version"])
        except Exception:
            self.saved_with = "unknown"

    # ---- features ------------------------------------------------------------------------------------------
    def _row(self, t: Transaction) -> List[float]:
        d = t.model_dump()
        row = []
        for name in self.features:
            if name == "log_amount":
                v = float(np.log1p(t.transaction_amount))
            elif name in d and not isinstance(d[name], str):
                v = d[name]
                v = np.nan if v is None else float(v)             # unknown stays NaN, as in training
            elif name.startswith("payment_channel_"):
                v = 1.0 if d["payment_channel"] == name[len("payment_channel_"):] else 0.0
            elif name.startswith("merchant_category_"):
                v = 1.0 if d["merchant_category"] == name[len("merchant_category_"):] else 0.0
            else:
                raise KeyError(f"model feature '{name}' cannot be built from the request")
            row.append(v)
        return row

    def predict(self, txs: List[Transaction]):
        X = np.array([self._row(t) for t in txs], dtype=np.float32)
        scores = self.booster.predict(xgb.DMatrix(X, feature_names=self.features, missing=np.nan))
        results = []
        for t, p in zip(txs, scores):
            p = float(p)
            decision = "BLOCK" if p >= self.block_threshold else "REVIEW" if p >= self.review_threshold else "ALLOW"
            results.append({
                "transaction_id": t.transaction_id, "fraud_probability": round(p, 6), "decision": decision,
                "reason_codes": reason_codes(t), "review_threshold": self.review_threshold,
                "block_threshold": self.block_threshold, "model_version": self.version})
        return results
