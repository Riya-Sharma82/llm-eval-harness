import json

from ..config import settings
from .base import Scorer, ScoreResult

RUBRIC = """You are a strict evaluator. Score the candidate answer against the reference answer.

Question:
{prompt}

Reference answer:
{expected}

Candidate answer:
{output}

Score each dimension from 0 to 5:
- correctness: is the answer factually right?
- completeness: does it cover what the reference covers?
- hallucination: 5 means no made-up content, 0 means mostly made up

Reply with JSON only, no other text:
{{"correctness": int, "completeness": int, "hallucination": int, "reason": "one sentence"}}"""


class LLMJudgeScorer(Scorer):
    """Asks a stronger model to grade the output against the reference.

    The most flexible scorer but also the slowest and costs tokens,
    so I usually pair it with a cheap one like keyword.
    """
    name = "llm_judge"

    def __init__(self, model=None, pass_threshold=0.7):
        self.model = model or settings.judge_model or settings.default_model
        self.pass_threshold = pass_threshold

    async def score(self, prompt, expected, output, llm=None):
        if llm is None:
            return ScoreResult(self.name, 0.0, False, "no llm client given, can't judge")
        resp = await llm.chat(self.model, RUBRIC.format(prompt=prompt, expected=expected, output=output))
        if resp.error:
            return ScoreResult(self.name, 0.0, False, f"judge call failed: {resp.error}")
        try:
            text = resp.text.strip().strip("`")
            if text.startswith("json"):
                text = text[4:].strip()
            data = json.loads(text)
            dims = [float(data[k]) / 5 for k in ("correctness", "completeness", "hallucination")]
            score = sum(dims) / len(dims)
            return ScoreResult(self.name, score, score >= self.pass_threshold, data.get("reason", ""))
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            return ScoreResult(self.name, 0.0, False, f"couldn't parse judge reply: {exc}")
