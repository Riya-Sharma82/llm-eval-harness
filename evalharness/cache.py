import hashlib
import json
import logging

log = logging.getLogger(__name__)


class ResponseCache:
    """Caches LLM responses so re-running an eval doesn't re-hit the API.

    Uses Redis when REDIS_URL is set and reachable, otherwise just a dict
    (fine for local runs, it just won't survive a restart).
    """

    def __init__(self, redis_url: str = ""):
        self._redis = None
        self._memory = {}
        if redis_url:
            try:
                import redis
                self._redis = redis.Redis.from_url(redis_url, socket_timeout=2)
                self._redis.ping()
                log.info("cache: using redis at %s", redis_url)
            except Exception as exc:
                log.warning("cache: redis unavailable (%s), falling back to memory", exc)
                self._redis = None

    @staticmethod
    def make_key(model: str, prompt: str, **params) -> str:
        raw = json.dumps({"model": model, "prompt": prompt, "params": params}, sort_keys=True)
        return "evalharness:" + hashlib.sha256(raw.encode()).hexdigest()

    def get(self, key: str):
        if self._redis is not None:
            value = self._redis.get(key)
        else:
            value = self._memory.get(key)
        return json.loads(value) if value else None

    def set(self, key: str, value: dict, ttl_seconds: int = 86400):
        raw = json.dumps(value)
        if self._redis is not None:
            self._redis.set(key, raw, ex=ttl_seconds)
        else:
            self._memory[key] = raw
