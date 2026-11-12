import math

from .base import Scorer, ScoreResult


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class SemanticSimilarityScorer(Scorer):
    """Embeds expected and output, passes when cosine similarity clears the threshold.

    Catches answers that are right but worded differently, which exact_match can't.
    """
    name = "semantic"

    def __init__(self, threshold=0.85):
        self.threshold = threshold

    async def score(self, prompt, expected, output, llm=None):
        if llm is None:
            return ScoreResult(self.name, 0.0, False, "no llm client given, can't embed")
        try:
            ea = await llm.embed(expected)
            eb = await llm.embed(output)
        except Exception as exc:
            return ScoreResult(self.name, 0.0, False, f"embedding error: {exc}")
        sim = cosine(ea, eb)
        return ScoreResult(self.name, sim, sim >= self.threshold,
                           f"cosine {sim:.3f} vs threshold {self.threshold}")
