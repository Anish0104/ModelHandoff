"""CLINC150 loading, cleaning and splits. No test prints or checks an exam label."""

import copy
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml

from modelhandoff import clinc, data
from modelhandoff.dedup import chunks, close_matches

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def settings():
    return yaml.safe_load((ROOT / "configs/clinc150.yaml").read_text())["data"]


@pytest.fixture(scope="module")
def content(settings):
    return clinc.read_file(settings, ROOT / "data/raw")


@pytest.fixture(scope="module")
def made(content, settings):
    return clinc.split(content, settings)


def test_published_sizes(content):
    assert {k: len(v) for k, v in content.items()} == {
        "train": 15000, "val": 3000, "test": 4500, "oos_train": 250, "oos_val": 100, "oos_test": 1000}


def test_split_sizes(made):
    splits, removed = made
    assert {k: len(v) for k, v in clinc.ids(splits).items()} == {
        "prompt": 500, "rehearsal": 799, "spare": 1589, "recorded": 7500, "later": 5706}
    assert removed == {
        "tuning_close_to_the_exam": 100, "tuning_repeats": 112, "training_close_to_the_exam": 579,
        "training_close_to_tuning": 280, "training_repeats": 1185}


def test_every_intent_is_in_both_tuning_sets(made):
    for part, each, outside in (("prompt", 3, 50), ("rehearsal", 5, 49)):
        counts = Counter(e.label for e in getattr(made[0], part))
        assert counts.pop(clinc.OUT_OF_SCOPE) == outside
        assert len(counts) == 150 and set(counts.values()) == {each}


def test_no_question_is_in_two_sets(made):
    listed = [i for part in clinc.ids(made[0]).values() for i in part]
    assert len(listed) == len(set(listed))


def test_nothing_kept_matches_the_exam_or_tuning(content, made, settings):
    splits, limit = made[0], settings["near_duplicate_threshold"]
    tuning = splits.prompt + splits.rehearsal + splits.spare
    training = splits.recorded + splits.later
    exam = [chunks(t) for t in clinc.exam_texts(content)]
    kept = [chunks(q.text) for q in tuning + training]
    assert not any(len(m) for m in close_matches(kept, exam, limit))
    assert not any(len(m) for m in close_matches(kept[len(tuning):], kept[: len(tuning)], limit))


def small(intents=4):
    """A made-up dataset. Each text is unique enough to survive cleaning."""
    def rows(part, count, label=None):
        return [[" ".join(data.sha256(f"{part}{i}{k}".encode())[:9] for k in range(4)),
                 label or f"intent_{i % intents}"] for i in range(count)]
    return {"train": rows("a", 40), "val": rows("b", 40), "test": rows("c", 20),
            "oos_train": rows("d", 6, "oos"), "oos_val": rows("e", 8, "oos"), "oos_test": rows("f", 5, "oos")}


SMALL = {"near_duplicate_threshold": 0.7, "split_seed": 1, "recorded_in_scope": 20,
         "prompt_set": {"per_intent": 3, "out_of_scope": 4},
         "rehearsal_set": {"per_intent": 5, "out_of_scope": 4}}


def test_training_and_exam_labels_change_nothing():
    content = small()
    swapped = copy.deepcopy(content)
    for part in ("train", "oos_train", "test", "oos_test"):
        for row in swapped[part]:
            row[1] = "a label that must never be used"
    assert clinc.split(content, SMALL) == clinc.split(swapped, SMALL)


def test_training_questions_have_no_label_field():
    splits, _ = clinc.split(small(), SMALL)
    assert splits.recorded and splits.later
    assert all(type(q) is data.Question for q in splits.recorded + splits.later)


def test_planted_copies_are_removed():
    content = small()
    copies = {"val": content["test"][0][0], "train": content["oos_test"][0][0]}
    for part, text in copies.items():
        content[part].append([text.upper() + "!", "intent_0"])
    content["train"].append([content["val"][1][0], "intent_1"])
    content["train"].append([content["train"][2][0], "intent_3"])
    splits, removed = clinc.split(content, SMALL)
    assert removed == {"tuning_close_to_the_exam": 1, "tuning_repeats": 0, "training_close_to_the_exam": 1,
                       "training_close_to_tuning": 1, "training_repeats": 1}
    assert clinc.split(content, SMALL)[0] == splits  # the same every time


def test_all_out_of_scope_training_questions_are_recorded_first():
    splits, _ = clinc.split(small(), SMALL)
    outside = {f"train-{i:05d}" for i in range(40, 46)}
    assert outside <= {q.id for q in splits.recorded} and len(splits.recorded) == 26
    assert not outside & {q.id for q in splits.later}


def test_too_few_tuning_questions_is_an_error():
    content = small()
    content["val"] = content["val"][:20]
    with pytest.raises(ValueError, match="only 5 tuning questions"):
        clinc.split(content, SMALL)


def test_changed_file_is_refused(tmp_path, settings):
    (tmp_path / "clinc150").mkdir()
    (tmp_path / "clinc150" / f"{settings['file']}.json").write_text(json.dumps(small()))
    with pytest.raises(ValueError, match="expected hash"):
        clinc.read_file(settings, tmp_path)


def test_only_the_cleaning_code_touches_exam_text():
    for path in (ROOT / "src/modelhandoff").glob("*.py"):
        if path.name != "clinc.py":
            assert "exam_texts" not in path.read_text() and "oos_test" not in path.read_text(), path
