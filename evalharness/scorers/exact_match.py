import re

from .base import Scorer, ScoreResult


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


class ExactMatchScorer(Scorer):
    # case + whitespace insensitive, so "Paris" and " paris\n" count as equal
    name = "exact_match"

    async def score(self, prompt, expected, output, llm=None):
        ok = normalize(expected) == normalize(output)
        reason = "" if ok else f"expected '{expected[:80]}', got '{output[:80]}'"
        return ScoreResult(self.name, 1.0 if ok else 0.0, ok, reason)
