import re

from .base import Scorer, ScoreResult


class KeywordScorer(Scorer):
    """Expected value holds keywords separated by '|', all must appear in the output.

    Partial credit: score is the fraction of keywords found, pass requires all of them.
    """
    name = "keyword"

    def __init__(self, keywords=None):
        self.keywords = [k.lower() for k in (keywords or [])]

    async def score(self, prompt, expected, output, llm=None):
        keywords = self.keywords or [k.strip().lower() for k in expected.split("|") if k.strip()]
        out = output.lower()
        missing = [k for k in keywords if k not in out]
        ok = not missing
        score = 1.0 - len(missing) / len(keywords) if keywords else 1.0
        reason = "" if ok else f"missing: {', '.join(missing)}"
        return ScoreResult(self.name, score, ok, reason)


class RegexScorer(Scorer):
    # expected value is treated as a regex pattern
    name = "regex"

    async def score(self, prompt, expected, output, llm=None):
        try:
            ok = re.search(expected, output, flags=re.IGNORECASE | re.DOTALL) is not None
        except re.error as exc:
            return ScoreResult(self.name, 0.0, False, f"invalid pattern: {exc}")
        reason = "" if ok else f"pattern /{expected[:60]}/ not found"
        return ScoreResult(self.name, 1.0 if ok else 0.0, ok, reason)
