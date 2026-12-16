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
