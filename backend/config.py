import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _resolve_path(env_key: str, default_rel: str) -> Path:
    raw = os.getenv(env_key, default_rel)
    p = Path(raw)
    return p if p.is_absolute() else (BASE_DIR / p)


GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
JWT_SECRET: str = os.getenv("JWT_SECRET", "curio-dev-secret-change-in-production").strip()
JWT_ALGORITHM: str = "HS256"
JWT_EXPIRY_HOURS: int = 24 * 7

DB_PATH: Path = _resolve_path("DB_PATH", "data/curio.db")
DATABASE_URL: str = os.getenv("DATABASE_URL", "").strip()
CHROMA_PATH: Path = _resolve_path("CHROMA_PATH", "data/chroma_db")
ARTIFACTS_PATH: Path = _resolve_path("ARTIFACTS_PATH", "data/artifacts.json")
FRONTEND_DIR: Path = BASE_DIR / "frontend"

EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
CHROMA_COLLECTION_NAME: str = "curio_exhibits"

# Cosine similarity threshold (1 - cosine_distance). Chunks below this are treated as irrelevant.
SIMILARITY_THRESHOLD: float = 0.28
TOP_K_CHUNKS: int = 4

FALLBACK_MESSAGE: str = "Sorry, I don't have that information in the museum's records."

