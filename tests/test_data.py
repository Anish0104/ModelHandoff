import csv
from dataclasses import fields

import pytest

from modelhandoff import data


def made_up_test_set(folder):
    """A tiny stand-in, so no test here reads the real test labels."""
    with (folder / "test.csv").open("w", newline="") as f:
        csv.writer(f).writerows([["text", "category"], ["Where is it?", "lost"], ["Hi", "greeting"]])
    return {"base_url": "unused", "test_sha256": data.sha256((folder / "test.csv").read_bytes())}


def test_published_sizes(config, raw_folder, train):
    """The file hash already pins the test labels, so they needn't be read to be checked."""
    assert len(train) == 10_003
    assert len({e.label for e in train}) == 77
    assert len(data.load_test_questions(config["data"], raw_folder)) == 3_080


def test_ids_are_unique(train):
    assert len({e.id for e in train}) == len(train)


def test_changed_file_is_rejected(tmp_path):
    (tmp_path / "train.csv").write_text("text,category\nhello,greeting\n")
    with pytest.raises(ValueError, match="expected hash"):
        data.fetch("unused", "train", "0" * 64, tmp_path)


def test_questions_carry_no_labels(tmp_path):
    questions = data.load_test_questions(made_up_test_set(tmp_path), tmp_path)
    assert [f.name for f in fields(questions[0])] == ["id", "text"]
    assert questions[0] == data.Question("test-00000", "Where is it?")


def test_labels_stay_closed_until_choices_are_frozen(tmp_path):
    settings, frozen = made_up_test_set(tmp_path), tmp_path / "frozen.json"
    with pytest.raises(PermissionError, match="frozen"):
        data.load_test_labels(settings, tmp_path, frozen)
    frozen.write_text("{}")
    assert data.load_test_labels(settings, tmp_path, frozen) == {
        "test-00000": "lost", "test-00001": "greeting"}
