from dataclasses import dataclass


@dataclass
class ScoreResult:
    name: str
    score: float  # 0.0 to 1.0
    passed: bool
    reason: str = ""


class Scorer:
    name = "base"

    async def score(self, prompt: str, expected: str, output: str, llm=None) -> ScoreResult:
        raise NotImplementedError
