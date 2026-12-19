"""Settings come from environment variables (or a .env file). No secrets are needed."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:      # python-dotenv is optional inside the container
    pass

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "sentinel_xgb_baseline.json"))
METRICS_PATH = Path(os.getenv("METRICS_PATH", ROOT / "models" / "metrics.json"))
# Score at or above this is BLOCK; between the model threshold (from metrics.json) and this is REVIEW.
BLOCK_THRESHOLD = float(os.getenv("BLOCK_THRESHOLD", "0.60"))
MAX_BATCH = 100
