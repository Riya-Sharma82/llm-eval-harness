import asyncio
import time
from dataclasses import dataclass

from openai import AsyncOpenAI

from .config import settings


@dataclass
class LLMResponse:
    text: str
    model: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str = ""


# USD per 1M tokens, (input, output). Rough numbers, update as prices change.
MODEL_PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "llama-3.3-70b-versatile": (0.59, 0.79),
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    prices = MODEL_PRICES.get(model)
    if not prices:
        return 0.0
    return (prompt_tokens * prices[0] + completion_tokens * prices[1]) / 1_000_000


class LLMClient:
    """Async client for any OpenAI-compatible endpoint (OpenAI, Groq, etc).

    A semaphore caps concurrent requests so we don't trip rate limits,
    and failed calls retry with backoff before giving up.
    """

    def __init__(self, api_key=None, base_url=None, max_concurrency=None, timeout=None, max_retries=None):
        self.client = AsyncOpenAI(
            api_key=api_key or settings.openai_api_key,
            base_url=base_url or settings.openai_base_url,
            timeout=timeout or settings.request_timeout,
        )
        self.semaphore = asyncio.Semaphore(max_concurrency or settings.max_concurrency)
        self.max_retries = max_retries if max_retries is not None else settings.max_retries

    async def chat(self, model: str, prompt: str, system: str = "", temperature: float = 0.0) -> LLMResponse:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        async with self.semaphore:
            last_error = ""
            for attempt in range(self.max_retries + 1):
                start = time.monotonic()
                try:
                    resp = await self.client.chat.completions.create(
                        model=model, messages=messages, temperature=temperature
                    )
                    latency = (time.monotonic() - start) * 1000
                    usage = resp.usage
                    return LLMResponse(
                        text=(resp.choices[0].message.content or "").strip(),
                        model=model,
                        latency_ms=latency,
                        prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                        completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    )
                except Exception as exc:
                    last_error = str(exc)
                    if attempt < self.max_retries:
                        await asyncio.sleep(2 ** attempt)
            return LLMResponse(text="", model=model, latency_ms=0, error=last_error)

    async def embed(self, text: str, model: str | None = None) -> list[float]:
        resp = await self.client.embeddings.create(model=model or settings.embedding_model, input=text)
        return resp.data[0].embedding
