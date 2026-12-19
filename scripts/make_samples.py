#!/usr/bin/env python3
"""Build request payloads from the HOLDOUT split of the SENTINEL kit (laptop side, needs the data files).

  python scripts/make_samples.py
Writes samples/holdout_5.json (2 fraud + 3 genuine), samples/holdout_100.json and samples/holdout_truth.json.
The truth file is only for you to compare against; it is never sent to the API.
"""
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass
BASE = Path(os.getenv("DATA_DIR", ROOT / "data" / "tables")).expanduser()


def read(table):
    files = sorted(glob.glob(str(BASE / table / "holdout" / "*.csv.gz")))
    if not files:
        raise SystemExit(f"No holdout shards for '{table}' under {BASE}. Set DATA_DIR in .env.")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


tx, ft, lb = read("transactions"), read("features"), read("labels")
df = tx.merge(ft, on="transaction_id").merge(lb[["transaction_id", "fraud_label"]], on="transaction_id")
FIELDS = ["transaction_id", "transaction_amount", "payment_channel", "merchant_category", "amount_to_avg_ratio",
          "is_new_device", "customer_merchant_distance_km", "is_new_city", "is_night", "hour_of_day",
          "has_recent_failures", "is_new_account", "txn_count_last_1h", "txn_amount_last_24h_paise",
          "distinct_customers_per_device_7d", "combined_risk_flags", "mcc_target_encoded_rate",
          "missing_customer_location", "missing_device", "cold_start", "customer_age", "account_age",
          "previous_transactions", "failed_transactions"]
BOOLS = {"is_new_device", "is_new_city", "is_night", "has_recent_failures", "is_new_account",
         "missing_customer_location", "missing_device", "cold_start"}


def payload(row):
    out = {}
    for f in FIELDS:
        v = row[f]
        if f in BOOLS:
            v = None if pd.isna(v) else (v if isinstance(v, (bool, np.bool_)) else str(v) == "True")
            v = None if v is None else bool(v)
        elif pd.isna(v):
            v = None
        elif isinstance(v, (np.integer,)):
            v = int(v)
        elif isinstance(v, (np.floating,)):
            v = float(v)
        out[f] = v
    return out


rng = np.random.default_rng(7)
fraud = df[df.fraud_label == 1]
five = pd.concat([fraud.sample(2, random_state=7), df[df.fraud_label == 0].sample(3, random_state=7)])
hundred = df.sample(100, random_state=11)
(ROOT / "samples").mkdir(exist_ok=True)
(ROOT / "samples" / "holdout_5.json").write_text(json.dumps([payload(r) for _, r in five.iterrows()], indent=2))
(ROOT / "samples" / "holdout_100.json").write_text(json.dumps([payload(r) for _, r in hundred.iterrows()]))
truth = {r.transaction_id: int(r.fraud_label) for _, r in pd.concat([five, hundred]).iterrows()}
(ROOT / "samples" / "holdout_truth.json").write_text(json.dumps(truth, indent=2))
print(f"holdout rows: {len(df):,} (fraud {int(df.fraud_label.sum())})")
print("holdout_5.json  :", ", ".join(f"{r.transaction_id}(fraud={r.fraud_label})" for _, r in five.iterrows()))
print(f"holdout_100.json: 100 random holdout transactions ({int(hundred.fraud_label.sum())} fraud)")
