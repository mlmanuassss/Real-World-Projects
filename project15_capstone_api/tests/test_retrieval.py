import json, os
import numpy as np
import pytest

EXAM = os.path.join(os.path.dirname(__file__), "exam.json")


def test_query_embedding_is_unit_length(retriever):
    assert abs(np.linalg.norm(retriever.embed("secret key")) - 1) < 1e-4


def test_search_finds_the_right_passage_often_enough(retriever):
    """A regression check: if search quality drops, the build fails."""
    gold = json.load(open(EXAM))[20:]
    hits = [e["chunk"] in [i for i, _ in retriever.search(e["question"], 4)]
            for e in gold]
    assert np.mean(hits) >= 0.65, f"hit rate fell to {np.mean(hits):.0%}"


def test_search_takes_well_under_a_second(retriever):
    import time
    t = time.time()
    for _ in range(20):
        retriever.search("How do I use blueprints?", 4)
    assert (time.time() - t) / 20 < 0.25
