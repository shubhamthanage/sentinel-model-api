# SENTINEL model API: host the XGBoost baseline on a cloud VM

Serves the **Task 4 XGBoost baseline** as a live API, packaged in Docker and run on an AWS EC2 VM, then called from my laptop over the public IP, timed, and deleted the same day.

- Model comes from Task 4: `sentinel-xgboost-baseline` (`models/sentinel_xgb_baseline.json` + `metrics.json`)

## 1. The API
| Method | Path | What it does |
|---|---|---|
| GET | `/health` | status, model version, feature count, thresholds, XGBoost versions |
| POST | `/predict` | one transaction in: `fraud_probability`, `decision`, `reason_codes` out |
| POST | `/predict/batch` | `{"transactions": [...]}` with 1 to 100 transactions |
| GET | `/docs` | Swagger UI |

A transaction is described by the SENTINEL features known at decision time (the same fields as the `features` and `transactions` tables). Unknown values (no device, no location, no history) are sent as `null`, never `0`; the model learned to handle missing values. The full example is in `/docs`.

Response:
```json
{"transaction_id": "TX_0000100585", "fraud_probability": 0.7433, "decision": "BLOCK",
 "reason_codes": ["R03_ODD_HOUR", "R04_FAILED_ATTEMPTS", "R05_AMOUNT_SPIKE", "R07_VELOCITY", "R08_HIGH_RISK_MCC"],
 "review_threshold": 0.1385, "block_threshold": 0.6, "model_version": "sentinel-xgb-baseline@2026-11-29T12:38:27+00:00"}
```
- **Decision:** score below the Task 4 threshold (read from `metrics.json`) = `ALLOW`; at or above it = `REVIEW`; at or above `BLOCK_THRESHOLD` (default 0.60, my assumption, change in `.env`) = `BLOCK`.
- **Reason codes** R01 to R08 are rules on the input features. They reproduce the dataset's own `reason_codes` column exactly (checked on 105 holdout transactions, 0 differences). They explain the *situation*, they are not SHAP values of the model.
- The model loads **once at startup**. If the model files are missing the service refuses to start with a clear message.
- Bad input (wrong type, unknown category, negative amount, more than 100 in a batch) returns HTTP 422.
- Every response carries `X-Process-Time-ms`, the server's own processing time.
- Offline check: API scores equal Task 4's offline scoring to within 5e-7 (rounding to 6 decimals).

## 2. Run locally
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt -r requirements-client.txt
cp ../sentinel-xgboost-baseline/models/sentinel_xgb_baseline.json models/
cp ../sentinel-xgboost-baseline/metrics.json models/metrics.json     # from your Task 4 repo
pytest -v                                                            # 20 tests, use a tiny synthetic model
uvicorn app.main:app --port 8000
curl http://localhost:8000/health
python scripts/call_five.py http://localhost:8000
```
`pip show xgboost` in your Task 4 environment tells you which version saved the model. A newer XGBoost can load an older model; if yours is newer than the pin in `requirements.txt` (`xgboost-cpu==3.4.1`), raise the pin. `/health` shows `model_saved_with_xgboost`.

`scripts/make_samples.py` (needs the kit's `data/tables`, set `DATA_DIR`) rebuilt `samples/` from the **holdout** split: `holdout_5.json` (2 fraud, 3 genuine), `holdout_100.json` (100 random rows) and `holdout_truth.json` (the real labels, never sent to the API).

## 3. Docker
```bash
docker build -t sentinel-api .
docker run -p 8000:8000 sentinel-api
docker images sentinel-api
```
`python:3.12-slim`, dependencies installed before the code (cached layer), non-root user, `libgomp1` for XGBoost, healthcheck on `/health`, pinned `requirements.txt` (uses `xgboost-cpu`, the same library without CUDA, which keeps the image small). Image size: 117 MB content (532 MB on disk), from `docker images sentinel-api` on my laptop.

## 4. Deploy on an AWS EC2 VM
Free-tier `t3.micro` (Amazon Linux 2023). Use an identity that may launch EC2 (admin profile), not the restricted `sentinel-user`.
```bash
AWS_PROFILE=default AWS_REGION=ap-south-1 ./scripts/ec2_up.sh     # key pair + security group + instance with Docker; prints the IP
```
The security group allows SSH (22) and the API (8000) **only from my current IP**, not from the whole internet.
```bash
source .ec2_state                  # ec2_up.sh saved IP=... here
ssh -i sentinel-api-key.pem ec2-user@$IP "mkdir -p ~/sentinel-api"
scp -i sentinel-api-key.pem -r app models requirements.txt Dockerfile .dockerignore ec2-user@$IP:~/sentinel-api/
ssh -i sentinel-api-key.pem ec2-user@$IP
# on the VM:
cd sentinel-api && docker build -t sentinel-api . && docker run -d --name sentinel-api -p 8000:8000 --restart unless-stopped sentinel-api
curl localhost:8000/health && docker images sentinel-api && exit
```
Build the image **on the VM** (the VM is x86; a Mac with Apple Silicon would build an ARM image that will not run there).

From my laptop, over the public IP:
```bash
python scripts/call_five.py http://$IP:8000
python scripts/benchmark.py http://$IP:8000
```

## 5. Results (from my run)
Called from my laptop over the VM's public IP (`35.154.60.47`). `/health` returned `status: ok`, 35 features, review threshold 0.1385, block threshold 0.6, XGBoost 3.4.1 (the same version that saved the model).

**Five holdout transactions over the public IP**

| Transaction | Amount (Rs) | Probability | Decision | Actual | Reason codes |
|---|---|---|---|---|---|
| TX_0000100585 | 27,346.24 | 0.7433 | BLOCK | FRAUD | R03_ODD_HOUR, R04_FAILED_ATTEMPTS, R05_AMOUNT_SPIKE, R07_VELOCITY, R08_HIGH_RISK_MCC |
| TX_0000096585 | 12,054.05 | 0.8227 | BLOCK | FRAUD | R02_GEO_MISMATCH, R03_ODD_HOUR, R04_FAILED_ATTEMPTS, R05_AMOUNT_SPIKE, R07_VELOCITY, R08_HIGH_RISK_MCC |
| TX_0000099616 | 716.72 | 0.0078 | ALLOW | genuine | R02_GEO_MISMATCH, R03_ODD_HOUR, R04_FAILED_ATTEMPTS, R07_VELOCITY, R08_HIGH_RISK_MCC |
| TX_0000104535 | 798.59 | 0.0002 | ALLOW | genuine | R02_GEO_MISMATCH |
| TX_0000108240 | 1,341.00 | 0.0002 | ALLOW | genuine | R02_GEO_MISMATCH |

All five decisions match the real labels: both frauds are blocked and the three genuine transactions are allowed. TX_0000099616 shows that the reason codes describe the situation, not the model: it triggers five rules but the model still scores it 0.0078.

![Five holdout transactions scored over the public IP](docs/five.png)

**Latency, 100 sequential requests from my laptop to the VM** (full round trip, 5 warm-up excluded)

| Average | p50 | p95 | p99 | Min / max | Server-side average (p95) | Batch of 100 |
|---|---|---|---|---|---|---|
| 21.6 ms | 21.9 ms | 22.8 ms | 23.9 ms | 19.2 / 25.0 ms | 2.38 ms (2.75 ms) | 49.2 ms (0.49 ms per transaction) |

The server (FastAPI + XGBoost) spends about 2.4 ms per request; the other ~19 ms is the network and HTTP. Sending 100 transactions in one batch costs 0.49 ms each instead of ~21.6 ms.

![Latency benchmark over the public IP](docs/benchmark.png)

## 6. Does this model need a GPU?
**No.** Training and inference are different jobs:
- **Training** repeats the same arithmetic over the whole dataset many times (here 24 settings x up to 600 trees x 58k rows). That is heavy, parallel work, which is what a GPU is good at (XGBoost can even train with `device="cuda"`). Even so, this small baseline trained on a CPU in under a minute.
- **Inference** here scores **one row** (35 numbers) through about a hundred small decision trees: that is microseconds of arithmetic. A GPU would be slower for this, because copying one row to the card and back costs more than the calculation. In my measurements the server spends only a few milliseconds per request, and most of the latency a client sees is the **network and HTTP**, not the model.
- A GPU starts to matter for inference when the model is big (an LLM or deep network, like SENTINEL's fine-tuned explainer) or when thousands of rows are scored in one go. The tree model is small and CPU-friendly, so a `t3.micro` is enough.

**`nvidia-smi`** (the NVIDIA GPU monitor, which exists only on a GPU machine): it lists each GPU's model, driver and CUDA version, memory used / total, GPU utilisation %, temperature, power draw, and the processes using the GPU. On a GPU VM during training you would see memory and utilisation jump; during this model's inference both would stay near zero. On my `t3.micro` there is no GPU and no NVIDIA driver, so `nvidia-smi` is not installed there, which is itself the answer: this API runs entirely on the CPU.

## 7. Clean-up (delete, not stop)
```bash
./scripts/ec2_down.sh      # terminates the instance, waits, deletes the security group, key pair and local .pem
```
It finishes by listing instances still pending/running with the name `sentinel-api`; the list must be empty. After the demo I deleted the instance (**terminated**, not stopped) from the AWS console the same day, so nothing is left running or billing.

## 8. Security notes and limits
- No keys, passwords or `.tfstate` in the repo. `.pem`, `.env` and `.ec2_state` are git-ignored; AWS access uses a profile.
- The API has **no authentication** and plain HTTP: fine for a one-day demo locked to my IP, not for production (add HTTPS, an API key or gateway, rate limits).
- The model is a **baseline trained on synthetic data**; probabilities are not calibrated (class weighting inflates them). Treat the 0.60 block line as a placeholder.
- The VM was a single small instance: no load balancer, no auto-scaling, no monitoring.
- Do not commit anything from `data/`; samples contain only synthetic holdout rows.
