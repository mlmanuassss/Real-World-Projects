"""The real service with a stand-in model that waits MODEL_DELAY seconds.

Used to measure the service itself (search, checks, logging) without spending model
calls, and to see what a slow model does to throughput.
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.main import Settings, create_app
from app.retrieval import Retriever


class SlowFake:
    def __init__(self, delay):
        self.delay = delay

    def generate(self, system, user, max_tokens=400):
        time.sleep(self.delay)
        return {"text": "Use the application factory [1].", "in": 900, "out": 40}


app = create_app(Retriever(os.environ.get("ARTIFACTS", "artifacts")),
                 SlowFake(float(os.environ.get("MODEL_DELAY", "0"))),
                 Settings(rate_per_min=10**9))
