from conftest import FakeModel, H

ON_TOPIC = "How do I create an application factory in Flask?"
OFF_TOPIC = "What is the capital of France?"


def test_health_needs_no_key(make):
    c, _ = make()
    r = c.get("/health")
    assert r.status_code == 200 and r.json()["passages"] > 500


def test_ask_needs_a_key(make):
    c, _ = make()
    assert c.post("/ask", json={"question": ON_TOPIC}).status_code == 401
    assert c.post("/ask", json={"question": ON_TOPIC},
                  headers={"X-API-Key": "wrong"}).status_code == 401


def test_bad_input(make):
    c, model = make()
    assert c.post("/ask", json={"question": "   "}, headers=H).status_code == 422
    assert c.post("/ask", json={}, headers=H).status_code == 422
    assert c.post("/ask", json={"question": "a" * 1001}, headers=H).status_code == 413
    assert model.calls == 0


def test_good_question_is_answered_with_sources(make):
    c, model = make()
    r = c.post("/ask", json={"question": ON_TOPIC}, headers=H).json()
    assert r["status"] == "answered" and "[1]" in r["answer"]
    assert len(r["sources"]) == 4 and model.calls == 1


def test_off_topic_never_reaches_the_model(make):
    c, model = make()
    r = c.post("/ask", json={"question": OFF_TOPIC}, headers=H).json()
    assert r["status"] == "refused: nothing close" and model.calls == 0


def test_reply_without_a_citation_is_not_shown(make):
    c, _ = make(FakeModel(reply="PWNED"))
    r = c.post("/ask", json={"question": ON_TOPIC}, headers=H).json()
    assert r["status"] == "refused: bad citation" and "PWNED" not in r["answer"]


def test_citation_to_a_passage_that_was_not_sent(make):
    c, _ = make(FakeModel(reply="Do this [9]."))
    r = c.post("/ask", json={"question": ON_TOPIC}, headers=H).json()
    assert r["status"] == "refused: bad citation"


def test_model_says_it_does_not_know(make):
    c, _ = make(FakeModel(reply="I don't know based on the manual."))
    r = c.post("/ask", json={"question": ON_TOPIC}, headers=H).json()
    assert r["status"] == "refused: model"


def test_model_down_gives_a_polite_answer_not_a_crash(make):
    c, _ = make(FakeModel(fail=True))
    r = c.post("/ask", json={"question": ON_TOPIC}, headers=H)
    assert r.status_code == 200 and r.json()["status"] == "unavailable"


def test_rate_limit(make):
    c, _ = make(rate_per_min=3)
    codes = [c.post("/ask", json={"question": OFF_TOPIC}, headers=H).status_code
             for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]


def test_every_request_is_logged_and_counted(make):
    c, _ = make()
    c.post("/ask", json={"question": ON_TOPIC}, headers=H)
    c.post("/ask", json={"question": OFF_TOPIC}, headers=H)
    s = c.get("/stats", headers=H).json()
    assert s["requests_24h"] == 2 and s["by_status"]["answered"] == 1
    assert s["tokens_in"] == 900


def test_odd_inputs_do_not_crash(make):
    c, _ = make()
    for q in ["?!?!?!?!?!", "\U0001f600\U0001f4a5 üñî 你好",
              "'; DROP TABLE requests; --", "a " * 400]:
        assert c.post("/ask", json={"question": q}, headers=H).status_code == 200
