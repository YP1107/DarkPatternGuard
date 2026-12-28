import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _int_env(name, default):
    raw = os.getenv(name, str(default))
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be a whole number, got {raw!r}") from None


DB_HOST = os.getenv("DB_HOST", "127.0.0.1")
DB_PORT = _int_env("DB_PORT", 3306)
DB_NAME = os.getenv("DB_NAME", "darkpatternguard")
DB_USER = os.getenv("DB_USER", "dpg_user")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

DATA_DIR = BASE_DIR / "data"
MOCK_SHOPS_DIR = DATA_DIR / "mock_shops"
LABELS_DIR = DATA_DIR / "labels"
CMA_GUIDANCE_DIR = DATA_DIR / "cma_guidance"
SNAPSHOTS_DIR = DATA_DIR / "snapshots"


def require_db_settings():
    """Call before connecting. Fails with a clear message if settings are missing."""
    required = {"DB_NAME": DB_NAME, "DB_USER": DB_USER, "DB_PASSWORD": DB_PASSWORD}
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise RuntimeError(
            f"Missing settings: {', '.join(missing)}. "
            "Copy .env.example to .env and fill them in."
        )

def _bool_env(name, default=False):
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _float_env(name, default):
    raw = os.getenv(name, str(default))
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None


# Public websites are OFF by default. Turn on in .env for demos: ALLOW_EXTERNAL_SITES=true
ALLOW_EXTERNAL_SITES = _bool_env("ALLOW_EXTERNAL_SITES")
EXTERNAL_MIN_SECONDS = _float_env("EXTERNAL_MIN_SECONDS", 5.0)  # pause between requests to one site
FETCH_CONTACT = os.getenv("FETCH_CONTACT", "")  # optional contact URL or email shown in the User-Agent