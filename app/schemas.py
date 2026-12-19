from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

CHANNELS = ["UPI", "card", "wallet", "net_banking"]          # spelling used in the SENTINEL data
CATEGORIES = ["education", "electronics", "food", "gaming", "gift_cards",
              "grocery", "healthcare", "other", "quick_commerce", "travel"]


class Transaction(BaseModel):
    """One payment attempt, described by the SENTINEL features known at decision time.
    Nullable fields are None when the value is unknown (no device, no location, no history): never send 0 for them."""
    model_config = ConfigDict(json_schema_extra={"example": {
        "transaction_id": "TX_0000095543", "transaction_amount": 24697.12, "payment_channel": "UPI",
        "merchant_category": "electronics", "amount_to_avg_ratio": 28.2969, "is_new_device": False,
        "customer_merchant_distance_km": None, "is_new_city": None, "is_night": True, "hour_of_day": 0,
        "has_recent_failures": True, "is_new_account": False, "txn_count_last_1h": 6,
        "txn_amount_last_24h_paise": 1088497, "distinct_customers_per_device_7d": 1.0, "combined_risk_flags": 2,
        "mcc_target_encoded_rate": 0.01504543, "missing_customer_location": True, "missing_device": False,
        "cold_start": False, "customer_age": 40, "account_age": 653, "previous_transactions": 14,
        "failed_transactions": 4}})

    transaction_id: Optional[str] = None
    transaction_amount: float = Field(gt=0, description="rupees")
    payment_channel: str
    merchant_category: Literal[tuple(CATEGORIES)]        # type: ignore[valid-type]
    amount_to_avg_ratio: Optional[float] = Field(None, ge=0)
    is_new_device: Optional[bool] = None
    customer_merchant_distance_km: Optional[float] = Field(None, ge=0)
    is_new_city: Optional[bool] = None
    is_night: bool
    hour_of_day: int = Field(ge=0, le=23)
    has_recent_failures: bool
    is_new_account: bool
    txn_count_last_1h: int = Field(ge=0)
    txn_amount_last_24h_paise: int = Field(ge=0)
    distinct_customers_per_device_7d: Optional[float] = Field(None, ge=0)
    combined_risk_flags: int = Field(ge=0)
    mcc_target_encoded_rate: float = Field(ge=0)
    missing_customer_location: bool
    missing_device: bool
    cold_start: bool
    customer_age: int = Field(ge=0, le=120)
    account_age: int = Field(ge=0)
    previous_transactions: int = Field(ge=0)
    failed_transactions: int = Field(ge=0)

    @field_validator("payment_channel")
    @classmethod
    def _channel(cls, v: str) -> str:
        for c in CHANNELS:
            if v.lower() == c.lower():
                return c
        raise ValueError(f"payment_channel must be one of {CHANNELS}")


class Prediction(BaseModel):
    transaction_id: Optional[str]
    fraud_probability: float
    decision: Literal["ALLOW", "REVIEW", "BLOCK"]
    reason_codes: List[str]
    review_threshold: float
    block_threshold: float
    model_version: str


class BatchRequest(BaseModel):
    transactions: List[Transaction] = Field(min_length=1, max_length=100)


class BatchResponse(BaseModel):
    count: int
    predictions: List[Prediction]
