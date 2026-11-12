from .base import Scorer, ScoreResult
from .exact_match import ExactMatchScorer
from .keyword import KeywordScorer, RegexScorer
from .semantic import SemanticSimilarityScorer
from .llm_judge import LLMJudgeScorer

SCORER_REGISTRY = {
    ExactMatchScorer.name: ExactMatchScorer,
    KeywordScorer.name: KeywordScorer,
    RegexScorer.name: RegexScorer,
    SemanticSimilarityScorer.name: SemanticSimilarityScorer,
    LLMJudgeScorer.name: LLMJudgeScorer,
}


def build_scorers(names):
    unknown = [n for n in names if n not in SCORER_REGISTRY]
    if unknown:
        raise ValueError(f"unknown scorers {unknown}, available: {sorted(SCORER_REGISTRY)}")
    return [SCORER_REGISTRY[n]() for n in names]
