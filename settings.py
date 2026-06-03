import os
from pathlib import Path
from dotenv import load_dotenv

# Load the .env file automatically
load_dotenv()

# ── Secrets (loaded from .env) ─────────────────────────────────────
OPENAI_API_KEY: str   = os.getenv("OPENAI_API_KEY", "")
FINE_TUNED_MODEL: str = os.getenv("FINE_TUNED_MODEL", "")

# Validate secrets on startup so failures are obvious immediately
if not OPENAI_API_KEY:
    raise EnvironmentError(
        "OPENAI_API_KEY is not set. Add it to your .env file:\n"
        "  OPENAI_API_KEY=sk-..."
    )
if not FINE_TUNED_MODEL:
    raise EnvironmentError(
        "FINE_TUNED_MODEL is not set. Add it to your .env file:\n"
        "  FINE_TUNED_MODEL=ft:gpt-4o-mini-..."
    )

# ── Non-secret config (overridable via .env) ───────────────────────
MODEL_PATH: Path = Path(__file__).parent / "utils" / "best_hybrid_v4_transformer.keras"

# Thresholds can be overridden via .env as a comma-separated string:
#   BEST_THRESHOLDS=0.45,0.5,0.5,0.5,0.5
BEST_THRESHOLDS: list[float] = [
    float(x)
    for x in os.getenv("BEST_THRESHOLDS", "0.61,0.49,0.44,0.35,0.42").split(",")
]

ECG_DISPLAY_DURATION: float = float(os.getenv("ECG_DISPLAY_DURATION", "10.0"))
REPORT_TEMPERATURE: float   = float(os.getenv("REPORT_TEMPERATURE", "0.3"))