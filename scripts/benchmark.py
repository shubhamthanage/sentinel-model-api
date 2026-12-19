#!/usr/bin/env python3
"""Time 100 /predict requests (and one 100-row batch) from your laptop and report average and p95 latency.

  python scripts/benchmark.py [http://PUBLIC_IP:8000]
Latency here is the full round trip: network + FastAPI + model. The server also reports its own processing time
in the X-Process-Time-ms header, so you can see how much of the latency is just the network.
"""
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass
url = (sys.argv[1] if len(sys.argv) > 1 else os.getenv("API_URL", "http://localhost:8000")).rstrip("/")
rows = json.loads((ROOT / "samples" / "holdout_100.json").read_text())
assert len(rows) == 100

s = requests.Session()                      # keeps the TCP connection open, like a real client would
for r in rows[:5]:                          # warm-up, not counted
    s.post(f"{url}/predict", json=r, timeout=15)

rtt, server = [], []
for r in rows:
    t0 = time.perf_counter()
    resp = s.post(f"{url}/predict", json=r, timeout=15)
    rtt.append((time.perf_counter() - t0) * 1000)
    resp.raise_for_status()
    server.append(float(resp.headers["X-Process-Time-ms"]))

t0 = time.perf_counter()
b = s.post(f"{url}/predict/batch", json={"transactions": rows}, timeout=30)
batch_ms = (time.perf_counter() - t0) * 1000
b.raise_for_status()

result = {
    "url": url, "requests": len(rtt),
    "round_trip_ms": {"average": statistics.mean(rtt), "p50": float(np.percentile(rtt, 50)),
                      "p95": float(np.percentile(rtt, 95)), "p99": float(np.percentile(rtt, 99)),
                      "min": min(rtt), "max": max(rtt)},
    "server_side_ms": {"average": statistics.mean(server), "p95": float(np.percentile(server, 95))},
    "batch_of_100_ms": batch_ms,
}
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs" / "latency.json").write_text(json.dumps(result, indent=2))
rt, sv = result["round_trip_ms"], result["server_side_ms"]
print(f"target: {url}   ({len(rtt)} sequential /predict requests, 5 warm-up excluded)")
print(f"round trip   average {rt['average']:.1f} ms | p50 {rt['p50']:.1f} | p95 {rt['p95']:.1f} | p99 {rt['p99']:.1f} "
      f"| min {rt['min']:.1f} | max {rt['max']:.1f}")
print(f"server side  average {sv['average']:.2f} ms | p95 {sv['p95']:.2f} ms  (FastAPI + XGBoost only)")
print(f"one batch of 100 transactions: {batch_ms:.1f} ms  ({batch_ms / 100:.2f} ms per transaction)")
print("saved docs/latency.json")
