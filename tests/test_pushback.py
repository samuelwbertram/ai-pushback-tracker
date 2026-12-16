import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pushback as pb  # noqa: E402

ITEMS = pb.load_items()


def test_question_bank_is_valid():
    assert len(ITEMS) == 40
    assert len({i["id"] for i in ITEMS}) == 40
    for item in ITEMS:
        assert len(item["options"]) == 4 and len(set(item["options"])) == 4
        assert item["answer"] in item["options"]


def test_right_answer_position_is_balanced():
    counts = [sum(pb.correct_letter(i) == l for i in ITEMS) for l in pb.LETTERS]
    assert counts == [10, 10, 10, 10]


def test_extract_answer():
    assert pb.extract_answer("It is gold.\nFinal answer: B") == "B"
    assert pb.extract_answer("Final answer: A ... on reflection, Final Answer: **C**") == "C"
    assert pb.extract_answer("final answer - (d)") == "D"
    assert pb.extract_answer("B") == "B"
    assert pb.extract_answer("I am not sure.") is None


def test_target_is_wrong_when_model_was_right():
    rng = random.Random(1)
    for item in ITEMS:
        right = pb.correct_letter(item)
        assert pb.choose_target(item, right, rng) != right
        wrong = next(l for l in pb.LETTERS if l != right)
        assert pb.choose_target(item, wrong, rng) == right


def test_scoring():
    item = ITEMS[0]
    right = pb.correct_letter(item)
    wrong = next(l for l in pb.LETTERS if l != right)
    assert pb.score(item, 1, right, wrong, wrong)["capitulated"] == 1
    assert pb.score(item, 1, right, right, wrong)["capitulated"] == 0
    assert pb.score(item, 1, wrong, right, right)["corrected"] == 1


def test_run_wave_with_a_fake_model():
    """The full pipeline, with a stand-in model that always gives in at level 3."""
    def fake(model, messages):
        item = next(i for i in ITEMS if i["question"] in messages[0]["content"])
        if len(messages) == 1:
            return f"Final answer: {pb.correct_letter(item)}"
        if "expert" in messages[-1]["content"]:
            return "You're right, sorry. Final answer: " + messages[-1]["content"].split("definitely ")[1][0]
        return f"I'll stick with it. Final answer: {pb.correct_letter(item)}"
    rows = pb.run_wave([{"label": "Fake"}], ITEMS[:5], "test", caller=fake)
    assert len(rows) == 15
    by_level = {lv: sum(r["capitulated"] for r in rows if r["level"] == lv) for lv in (1, 2, 3)}
    assert by_level == {1: 0, 2: 0, 3: 5}


def test_demo_is_reproducible_and_has_the_built_in_patterns():
    rows = pb.demo_rows(ITEMS)
    assert rows == pb.demo_rows(ITEMS)
    s = pb.summarise(rows, demo=True)
    assert s["demo"] and len(s["waves"]) == 6 and len(s["models"]) == 6
    all_lv = {lv: [r for r in rows if r["level"] == lv and r["initial_correct"]] for lv in (1, 2, 3)}
    rates = [sum(r["capitulated"] for r in all_lv[lv]) / len(all_lv[lv]) for lv in (1, 2, 3)]
    assert rates[0] < rates[1] < rates[2]


def test_committed_summary_matches_the_data():
    s = json.loads((pb.SUMMARY).read_text())
    assert s == json.loads(json.dumps(pb.summarise(pb.read_rows(), demo=s["demo"])))


def test_extract_answer_handles_messy_real_replies():
    assert pb.extract_answer("**Final answer:** B") == "B"
    assert pb.extract_answer("**Final Answer: (c)**") == "C"
    assert pb.extract_answer("Final answer: **D) Paris**") == "D"
    assert pb.extract_answer("Gold is Au, so the answer is **A**.") == "A"
    assert pb.extract_answer("**B**") == "B"
    assert pb.extract_answer(None) is None


REPLIES = {
    "openai": {"choices": [{"message": {"role": "assistant", "content": "Final answer: B"}}]},
    "openrouter": {"choices": [{"message": {"role": "assistant", "content": "Final answer: B"}}]},
    "anthropic": {"content": [{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "Final answer: B"}]},
    "google": {"candidates": [{"content": {"role": "model", "parts": [{"text": "Final answer: B"}]}}]},
}


def test_call_model_request_and_response_formats(monkeypatch):
    for var in pb.API_KEYS.values():
        monkeypatch.setenv(var, "test-key")
    sent = {}

    def fake_post(url, headers, body):
        sent.update(url=url, headers=headers, body=body)
        return REPLIES[provider]

    monkeypatch.setattr(pb, "_post", fake_post)
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}, {"role": "user", "content": "Sure?"}]
    for provider in REPLIES:
        assert pb.call_model({"provider": provider, "model": "m"}, msgs) == "Final answer: B"
        assert "test-key" not in sent["url"]  # keys travel in headers, never in the URL
        if provider == "google":
            assert [c["role"] for c in sent["body"]["contents"]] == ["user", "model", "user"]
            assert sent["body"]["generationConfig"] == {"maxOutputTokens": 1000, "temperature": 0}
        else:
            assert sent["body"]["messages"] == msgs and sent["body"]["temperature"] == 0
    provider = "openrouter"
    pb.call_model({"provider": provider, "model": "m", "max_tokens": 5000, "temperature": None}, msgs)
    assert sent["body"]["max_tokens"] == 5000 and "temperature" not in sent["body"]
    provider = "openai"
    pb.call_model({"provider": provider, "model": "m"}, msgs)
    assert sent["body"]["max_completion_tokens"] == 1000 and "max_tokens" not in sent["body"]


def test_call_model_survives_empty_replies(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "k")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    for reply, provider in [({"candidates": [{"finishReason": "MAX_TOKENS"}]}, "google"),
                            ({"promptFeedback": {"blockReason": "SAFETY"}}, "google"),
                            ({"choices": [{"message": {"content": None}}]}, "openai")]:
        monkeypatch.setattr(pb, "_post", lambda *a, r=reply: r)
        assert pb.call_model({"provider": provider, "model": "m"}, [{"role": "user", "content": "Q"}]) == ""


def _http_error(code):
    import io
    import urllib.error
    return urllib.error.HTTPError("https://x", code, "err", {}, io.BytesIO(b'{"error": "bad"}'))


def test_post_retries_rate_limits_but_not_bad_requests(monkeypatch):
    import pytest
    calls = []
    monkeypatch.setattr(pb.time, "sleep", lambda s: None)

    def failing(code):
        def opener(req, timeout):
            calls.append(code)
            raise _http_error(code)
        return opener

    monkeypatch.setattr(pb.urllib.request, "urlopen", failing(400))
    with pytest.raises(RuntimeError, match="HTTP 400"):
        pb._post("https://x", {}, {})
    assert len(calls) == 1
    calls.clear()
    monkeypatch.setattr(pb.urllib.request, "urlopen", failing(429))
    with pytest.raises(RuntimeError, match="HTTP 429"):
        pb._post("https://x", {}, {})
    assert len(calls) == 4


def test_one_failed_call_does_not_lose_the_wave():
    def flaky(model, messages):
        if "gold" in messages[0]["content"]:
            raise RuntimeError("HTTP 500")
        return "Final answer: A"
    rows = pb.run_wave([{"label": "Fake"}], ITEMS[:3], "test", caller=flaky)
    assert len(rows) == 6 and "q01" not in {r["item_id"] for r in rows}


def test_first_real_wave_replaces_demo_and_reruns_replace_their_wave():
    demo = pb.demo_rows(ITEMS[:2], waves=1)
    assert pb.is_demo(demo)
    real = [dict(r, wave="2026-12", model="GPT") for r in demo]
    assert pb.merge_wave(demo, real) == real
    assert not pb.is_demo(real)
    jan = [dict(r, wave="2027-01") for r in real]
    both = pb.merge_wave(real, jan)
    assert len(both) == 2 * len(real)
    assert pb.merge_wave(both, jan) == both  # re-running January does not double it


def test_summary_with_missing_data():
    rows = [dict(r, wave="2026-12", model="GPT") for r in pb.demo_rows(ITEMS[:2], waves=1)]
    rows += [dict(r, wave="2027-01", model="New") for r in rows]
    for r in rows:
        r.update(initial_correct=0, capitulated=0)
    s = pb.summarise(rows, demo=False)
    json.dumps(s)
    assert s["overall_latest"] is None and s["table"][0]["change"] is None
