from evalharness.cache import ResponseCache


def test_memory_cache_roundtrip():
    cache = ResponseCache(redis_url="")  # no redis -> memory
    key = cache.make_key("gpt-4o-mini", "hello")
    assert cache.get(key) is None
    cache.set(key, {"text": "hi"})
    assert cache.get(key) == {"text": "hi"}


def test_cache_key_is_stable_and_model_sensitive():
    k1 = ResponseCache.make_key("a", "hello")
    k2 = ResponseCache.make_key("a", "hello")
    k3 = ResponseCache.make_key("b", "hello")
    assert k1 == k2
    assert k1 != k3
