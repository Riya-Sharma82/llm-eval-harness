import os
from dataclasses import dataclass

# load .env automatically so you don't have to `source .env` manually
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not installed — env vars must be set manually


# everything is driven by env vars so the same code runs locally,
# in docker, or pointed at Groq instead of OpenAI
@dataclass
class Settings:
    database_url: str = os.environ.get("DATABASE_URL", "sqlite:///./evalharness.db")
    redis_url: str = os.environ.get("REDIS_URL", "")  # empty = in-memory cache
    openai_api_key: str = os.environ.get("OPENAI_API_KEY", "")
    openai_base_url: str = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    default_model: str = os.environ.get("DEFAULT_MODEL", "gpt-4o-mini")
    judge_model: str = os.environ.get("JUDGE_MODEL", "")  # falls back to default_model
    embedding_model: str = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
    request_timeout: float = float(os.environ.get("REQUEST_TIMEOUT", "60"))
    max_retries: int = int(os.environ.get("MAX_RETRIES", "3"))
    max_concurrency: int = int(os.environ.get("MAX_CONCURRENCY", "8"))


settings = Settings()
