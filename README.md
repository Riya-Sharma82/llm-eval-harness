# llm-eval-harness

A small tool for evaluating LLM outputs the way teams actually do it: run a fixed
set of prompts against a model, score the answers, and compare runs so you can tell
whether a prompt or model change made things better or quietly broke something.

I built this because I kept seeing "we evaluate our models" in job descriptions and
realised I didn't actually know how that worked in practice. Turns out it's basically
unit tests, but for prompts.

## What it does

- **Datasets**: versioned sets of prompts + expected answers (JSONL or CSV), stored in Postgres (or SQLite locally)
- **Runner**: fires prompts at any OpenAI-compatible API concurrently with `asyncio`, with retries and a concurrency cap so you don't trip rate limits
- **Scorers**, from cheap to fancy:
  - `exact_match` - case/whitespace insensitive string comparison
  - `keyword` - checks required keywords are present (partial credit)
  - `regex` - match the output against a pattern
  - `semantic` - embeds both answers and compares cosine similarity, so "The capital is Paris" still passes against "Paris"
  - `llm_judge` - asks another model to grade correctness / completeness / hallucination against a rubric
- **Caching**: identical prompt + model calls are cached in Redis (or memory) so re-running an eval doesn't burn tokens
- **Analysis**: accuracy per scorer, p50/p95 latency, token usage, cost estimate
- **Regression detection**: compare two runs item-by-item and it tells you exactly which prompts got worse
- **Dashboard**: tiny FastAPI + vanilla JS page showing run history, failures and comparisons

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export OPENAI_API_KEY=sk-...
# or use Groq's free tier, it's OpenAI-compatible:
# export OPENAI_API_KEY=gsk_... OPENAI_BASE_URL=https://api.groq.com/openai/v1

python -m evalharness.cli init-db
python -m evalharness.cli load-dataset datasets/example.jsonl --name basics
python -m evalharness.cli run --dataset basics --model gpt-4o-mini --scorers exact_match,semantic
python -m evalharness.cli report 1
python -m evalharness.cli compare 1 2     # did run 2 regress vs run 1?

python -m evalharness.cli serve           # dashboard on http://localhost:8000
```

With Docker (app + Postgres + Redis):

```bash
docker compose up --build
```

Tests:

```bash
pytest
```

## Design decisions I had to think through

- **sync SQLAlchemy + async API calls**: the runner is async where it matters
  (network calls to the LLM) but plain sync for the database. Mixing in
  `asyncpg`/async SQLAlchemy added complexity for zero benefit at this scale,
  since DB writes aren't the bottleneck.
- **layered scoring**: exact match is free but brittle, LLM judging is flexible
  but costs money and is non-deterministic. Running both on the same output and
  reporting per-scorer accuracy shows you where they disagree, which is usually
  the interesting part.
- **only successful responses get cached** - caching a rate-limit error would
  mean it "fails" forever.
- **regression comparison is keyed by dataset item, not position**, so adding new
  prompts to a dataset doesn't shift everything and produce nonsense diffs.

## What I learned

- `asyncio.gather` + a semaphore is enough for controlled concurrency, you don't
  need a task queue for this
- LLM-as-judge sounds fancy but the hard part is parsing its reply defensively,
  because it will eventually return prose instead of JSON
- percentiles are two lines of code, I don't know why I thought they were scary
- writing the regression comparison made me understand why teams gate prompt
  changes in CI the same way as code changes

## Project structure

```
evalharness/
  config.py      env-driven settings
  models.py      SQLAlchemy tables (datasets, items, runs, results)
  llm.py         async OpenAI-compatible client, retries + concurrency cap
  cache.py       Redis cache with in-memory fallback
  scorers/       one file per scorer, registry in __init__.py
  runner.py      the concurrent eval loop
  analysis.py    summaries, percentiles, cost, run comparison
  cli.py         typer CLI
  api/main.py    FastAPI dashboard + JSON API
tests/           pytest suite, uses a fake LLM so no API key needed
datasets/        example.jsonl to try it out
```
