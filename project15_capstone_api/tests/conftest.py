import os, sys
import pytest
from fastapi.testclient import TestClient
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.main import Settings, create_app
from app.llm import ModelUnavailable
from app.retrieval import Retriever

ARTIFACTS = os.path.join(os.path.dirname(__file__), "..", "artifacts")


class FakeModel:
    """Stands in for the language model: replies as told, and counts the calls."""
    def __init__(self, reply="Use the app factory pattern [1].", fail=False):
        self.reply, self.fail, self.calls = reply, fail, 0

    def generate(self, system, user, max_tokens=400):
        self.calls += 1
        if self.fail:
            raise ModelUnavailable("down")
        return {"text": self.reply, "in": 900, "out": 40}


@pytest.fixture(scope="session")
def retriever():
    if not os.path.exists(os.path.join(ARTIFACTS, "bge.onnx")):
        pytest.skip("run scripts/build_index.py first")
    return Retriever(ARTIFACTS)


@pytest.fixture
def make(retriever, tmp_path):
    def _make(model=None, **kw):
        model = model or FakeModel()
        st = Settings(api_keys={"secret"}, db_path=str(tmp_path / "t.db"), **kw)
        return TestClient(create_app(retriever, model, st)), model
    return _make

H = {"X-API-Key": "secret"}
