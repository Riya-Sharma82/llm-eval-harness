import asyncio

from evalharness.runner import run_evaluation
from evalharness.analysis import summarize_run
from evalharness.cache import ResponseCache
from conftest import FakeLLM


def test_full_run_with_fake_llm(session, dataset):
    # FakeLLM always says "4": item 1 (expected "4") passes, item 2 ("Paris") fails
    run_id = asyncio.run(run_evaluation(
        "toy", "fake-model", ["exact_match"],
        llm=FakeLLM(), cache=ResponseCache(), session=session,
    ))
    summary = summarize_run(run_id, session)
    assert summary["items"] == 2
    assert summary["accuracy"] == 0.5
    assert summary["errors"] == 0
    assert summary["tokens"]["prompt"] == 20  # 10 per call x 2 calls


def test_cache_avoids_second_api_call(session, dataset):
    cache = ResponseCache()
    llm = FakeLLM()
    asyncio.run(run_evaluation("toy", "fake-model", ["exact_match"],
                               llm=llm, cache=cache, session=session))
    calls_after_first_run = len(llm.calls)
    assert calls_after_first_run == 2

    asyncio.run(run_evaluation("toy", "fake-model", ["exact_match"],
                               llm=llm, cache=cache, session=session))
    assert len(llm.calls) == calls_after_first_run  # all served from cache
