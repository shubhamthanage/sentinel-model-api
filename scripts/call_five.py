#!/usr/bin/env python3
"""Call /predict with the five holdout transactions over the network (laptop to VM public IP)."""
import json
import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass
url = (sys.argv[1] if len(sys.argv) > 1 else os.getenv("API_URL", "http://localhost:8000")).rstrip("/")
rows = json.loads((ROOT / "samples" / "holdout_5.json").read_text())
truth = json.loads((ROOT / "samples" / "holdout_truth.json").read_text())

print(f"API: {url}")
print(requests.get(f"{url}/health", timeout=10).json(), "\n")
print(f"{'transaction':<16}{'amount':>12}{'probability':>13}  {'decision':<9}{'actual':<9}reason codes")
for r in rows:
    resp = requests.post(f"{url}/predict", json=r, timeout=10)
    resp.raise_for_status()
    p = resp.json()
    print(f"{p['transaction_id']:<16}{r['transaction_amount']:>12,.2f}{p['fraud_probability']:>13.4f}  "
          f"{p['decision']:<9}{'FRAUD' if truth[p['transaction_id']] else 'genuine':<9}{', '.join(p['reason_codes']) or '-'}")
