import asyncio
import logging
from datetime import datetime, timezone

from .cache import ResponseCache
from .database import SessionLocal
from .llm import LLMClient, estimate_cost
from .models import Dataset, Run, Result
from .scorers import build_scorers

log = logging.getLogger(__name__)


async def evaluate_item(item, model, scorers, llm, cache):
    # check the cache first, identical prompt + model never re-calls the API
    key = cache.make_key(model, item.prompt)
    cached_payload = cache.get(key)
    cached = cached_payload is not None

    if cached:
        resp_data = cached_payload
    else:
        resp = await llm.chat(model, item.prompt)
        resp_data = {
            "text": resp.text,
            "latency_ms": resp.latency_ms,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "error": resp.error,
        }
        if not resp.error:  # don't cache failures, we want to retry those
            cache.set(key, resp_data)

    scores = {}
    if not resp_data["error"]:
        for scorer in scorers:
            r = await scorer.score(item.prompt, item.expected, resp_data["text"], llm=llm)
            scores[r.name] = {"score": round(r.score, 4), "passed": r.passed, "reason": r.reason}

    aggregate = sum(s["score"] for s in scores.values()) / len(scores) if scores else 0.0
    passed = bool(scores) and all(s["passed"] for s in scores.values())

    return Result(
        item_id=item.id,
        prompt=item.prompt,
        expected=item.expected,
        output=resp_data["text"],
        scores=scores,
        aggregate_score=round(aggregate, 4),
        passed=int(passed),
        latency_ms=resp_data["latency_ms"],
        prompt_tokens=resp_data["prompt_tokens"],
        completion_tokens=resp_data["completion_tokens"],
        cost_usd=estimate_cost(model, resp_data["prompt_tokens"], resp_data["completion_tokens"]),
        cached=int(cached),
        error=resp_data["error"],
    )


async def run_evaluation(dataset_name, model, scorer_names, sample_size=None,
                         llm=None, cache=None, session=None):
    llm = llm or LLMClient()
    cache = cache or ResponseCache()
    scorers = build_scorers(scorer_names)

    own_session = session is None
    session = session or SessionLocal()
    try:
        dataset = session.query(Dataset).filter_by(name=dataset_name).first()
        if dataset is None:
            raise ValueError(f"dataset '{dataset_name}' not found, load it first")

        items = list(dataset.items)
        if sample_size:
            items = items[:sample_size]

        run = Run(dataset_name=dataset_name, model=model, scorers=",".join(scorer_names))
        session.add(run)
        session.commit()

        # gather runs everything concurrently; the semaphore inside llm.chat
        # is what actually caps how many API calls are in flight
        results = await asyncio.gather(*[evaluate_item(i, model, scorers, llm, cache) for i in items])
        for r in results:
            r.run_id = run.id
            session.add(r)

        run.finished_at = datetime.now(timezone.utc)
        run.status = "completed"
        session.commit()
        return run.id
    finally:
        if own_session:
            session.close()
