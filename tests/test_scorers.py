import asyncio

from evalharness.scorers import (ExactMatchScorer, KeywordScorer, RegexScorer,
                                 SemanticSimilarityScorer, LLMJudgeScorer)
from conftest import FakeLLM


def run(coro):
    return asyncio.run(coro)


def test_exact_match_ignores_case_and_whitespace():
    r = run(ExactMatchScorer().score("q", "Paris", "  paris\n"))
    assert r.passed and r.score == 1.0


def test_exact_match_fails_on_difference():
    r = run(ExactMatchScorer().score("q", "Paris", "London"))
    assert not r.passed and "London" in r.reason


def test_keyword_all_present():
    r = run(KeywordScorer().score("q", "sun|star", "The Sun is a star."))
    assert r.passed and r.score == 1.0


def test_keyword_partial_credit():
    r = run(KeywordScorer().score("q", "sun|moon", "The sun is out"))
    assert not r.passed
    assert r.score == 0.5
    assert "moon" in r.reason


def test_regex_scorer():
    ok = run(RegexScorer().score("q", r"\d{4}", "it happened in 1999"))
    bad = run(RegexScorer().score("q", r"\d{4}", "no digits here"))
    assert ok.passed and not bad.passed


def test_semantic_identical_text_passes():
    r = run(SemanticSimilarityScorer(threshold=0.99).score("q", "hello world", "hello world", llm=FakeLLM()))
    assert r.passed and abs(r.score - 1.0) < 1e-6


def test_semantic_different_text_below_threshold():
    r = run(SemanticSimilarityScorer(threshold=0.99).score("q", "aaaa", "zzzz", llm=FakeLLM()))
    assert not r.passed


def test_llm_judge_parses_json_reply():
    judge = FakeLLM(reply='{"correctness": 5, "completeness": 4, "hallucination": 5, "reason": "solid"}')
    r = run(LLMJudgeScorer().score("q", "4", "4", llm=judge))
    assert r.passed
    assert abs(r.score - (5 + 4 + 5) / 15) < 1e-6
    assert r.reason == "solid"


def test_llm_judge_handles_garbage_reply():
    judge = FakeLLM(reply="I cannot score this")
    r = run(LLMJudgeScorer().score("q", "4", "4", llm=judge))
    assert not r.passed
    assert "parse" in r.reason
