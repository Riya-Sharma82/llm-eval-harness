import os
import tempfile

# point at a throwaway sqlite file before anything imports evalharness.config
_db_path = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ["DATABASE_URL"] = f"sqlite:///{_db_path}"
os.environ["REDIS_URL"] = ""

import pytest

from evalharness.database import init_db, SessionLocal
from evalharness.models import Dataset, DatasetItem


@pytest.fixture()
def session():
    # wipe and rebuild so each test starts with an empty db
    from evalharness.database import Base, engine
    Base.metadata.drop_all(engine)
    init_db()
    s = SessionLocal()
    yield s
    s.close()


@pytest.fixture()
def dataset(session):
    ds = Dataset(name="toy", version="1")
    session.add(ds)
    session.flush()
    session.add(DatasetItem(dataset_id=ds.id, prompt="What is 2+2?", expected="4"))
    session.add(DatasetItem(dataset_id=ds.id, prompt="Capital of France?", expected="Paris"))
    session.commit()
    return ds


class FakeLLM:
    """Stands in for the real client so tests never touch the network."""

    def __init__(self, reply="4"):
        self.reply = reply
        self.calls = []

    async def chat(self, model, prompt, **kwargs):
        from evalharness.llm import LLMResponse
        self.calls.append((model, prompt))
        return LLMResponse(text=self.reply, model=model, latency_ms=5.0,
                           prompt_tokens=10, completion_tokens=2)

    async def embed(self, text, model=None):
        # deterministic fake embedding, good enough to test the math
        h = sum(ord(c) for c in text)
        return [float(h % 7 + 1), float(h % 5 + 1), float(h % 3 + 1)]
