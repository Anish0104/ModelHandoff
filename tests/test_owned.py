"""The recorder, the timing test and the choice, run with canned answers."""

import json
import sys

import pytest
import yaml

from modelhandoff import backup, clinc, ollama, owned
from modelhandoff.data import Example, Question
from modelhandoff.run import ROOT

CONFIG = yaml.safe_load((ROOT / "configs/clinc150.yaml").read_text())
MODEL = CONFIG["old_model"]["candidates"][0]
LABELS = {"yes", "no", clinc.OUT_OF_SCOPE}
QUESTIONS = [Question(f"q{i}", f"text {i}") for i in range(60)]


def make(tmp_path, reply=lambda *_: "yes", **changes):
    config = owned.smoke_config(CONFIG)
    config["old_model"] |= changes
    return owned.Context(config, tmp_path / "results", ollama.Canned(reply), smoke=True)


def record(ctx, prompt="a prompt"):
    return owned.ask_all(ctx, "record", MODEL, "labels", prompt, QUESTIONS, LABELS)


def test_a_stopped_session_repeats_no_saved_question(tmp_path, monkeypatch):
    """Stop in the 3rd batch, move the backup to a new machine, and go on there."""
    uploaded = []
    monkeypatch.setattr(backup, "save", lambda results, handle: uploaded.append(
        backup.pack(results, tmp_path / backup.BUNDLE)))
    first = make(tmp_path / "one", batch=20)
    first.backup = "me/new"
    real = first.old_model.reply

    def stops(model, prompt, question):
        if question == "text 45":
            raise ConnectionError("session ended")
        return real(model, prompt, question)

    first.old_model.reply = stops
    with pytest.raises(ConnectionError):
        record(first)
    assert len(uploaded) == 2

    second = make(tmp_path / "two", batch=20)
    backup.unpack(tmp_path / backup.BUNDLE, second.results)
    answers = record(second)
    assert [q for _, q in second.old_model.asked] == [f"text {i}" for i in range(40, 60)]
    assert list(answers) == [q.id for q in QUESTIONS]
    record(second)
    assert len(second.old_model.asked) == 20  # nothing is asked a third time


def test_a_different_setup_never_mixes_with_saved_answers(tmp_path):
    ctx = make(tmp_path)
    record(ctx)
    with pytest.raises(SystemExit, match="different setup"):
        record(ctx, prompt="a changed prompt")


def test_answers_from_the_cpu_are_not_saved(tmp_path):
    ctx = make(tmp_path)

    def on_cpu(name):
        raise SystemExit("Stopped: Ollama put part of the model on the CPU")

    ctx.old_model.confirm_gpu = on_cpu
    with pytest.raises(SystemExit, match="CPU"):
        record(ctx)
    assert not list(ctx.results.rglob("*.json"))


def test_timing_compares_the_first_and_last_minutes():
    """1 second each for 5 minutes, then 2 seconds each: the slower speed counts."""
    asked = [(float(i), 1.0) for i in range(300)] + [(300 + 2.0 * i, 2.0) for i in range(150)]
    found = owned.summarize_timing(asked, window=120)
    assert (found["median_first_window"], found["median_last_window"], found["slower_median"]) == (1, 2, 2)
    assert (found["questions"], found["minutes"], found["slowest_5_percent"]) == (450, 10, 2)


def test_timing_runs_for_ten_minutes_and_happens_once(tmp_path):
    ctx = make(tmp_path, timing=CONFIG["old_model"]["timing"])
    now = [0.0]
    ask = ctx.old_model.ask

    def slow(*args):
        now[0] += 1.5
        return ask(*args)

    ctx.old_model.ask = slow
    questions = [Example(q.id, q.text, "yes") for q in QUESTIONS]
    timed = owned.time_model(ctx, MODEL, "labels", "p", questions, clock=lambda: now[0])
    assert timed["minutes"] == 10 and timed["questions"] == 400 and timed["slower_median"] == 1.5
    assert len(ctx.old_model.asked) == 405  # 5 to warm up
    assert owned.time_model(ctx, MODEL, "labels", "p", questions, clock=lambda: now[0]) == timed
    assert len(ctx.old_model.asked) == 405


def scored(right, in_scope=None, invalid=0):
    in_scope = right - 25 if in_scope is None else in_scope
    return {"questions": 500, "right": right, "in_scope_questions": 450, "in_scope_right": in_scope,
            "out_of_scope_questions": 50, "out_of_scope_right": right - in_scope, "invalid": invalid}


def pick(speeds, scores):
    return owned.choose({m: {"slower_median": s} for m, s in speeds.items()}, scores, 2.5,
                        CONFIG["old_model"]["choice"])


def test_the_most_accurate_model_wins_when_the_others_are_far_behind():
    assert pick({"a": 0.5, "b": 2.0}, {"a": {"p": scored(400)}, "b": {"p": scored(411)}})[:2] == ("b", "p")


def test_within_two_points_the_fastest_wins():
    model, _, notes = pick({"a": 0.5, "b": 2.0}, {"a": {"p": scored(401)}, "b": {"p": scored(411)}})
    assert model == "a" and "fastest" in notes[-1]


def test_a_slow_model_is_out_however_accurate():
    model, _, notes = pick({"a": 0.5, "b": 2.6}, {"a": {"p": scored(400)}})
    assert model == "a" and "b is out" in notes[0]


def test_equal_prompts_go_to_the_shorter_and_invalid_ones_are_out():
    assert pick({"a": 1}, {"a": {"short": scored(400), "long": scored(400)}})[1] == "short"
    assert pick({"a": 1}, {"a": {"short": scored(430, invalid=26), "long": scored(400, invalid=25)}})[1] == "long"


def test_nothing_is_chosen_below_75_percent_in_scope():
    assert pick({"a": 1}, {"a": {"p": scored(385, in_scope=338)}})[0] == "a"
    model, prompt, notes = pick({"a": 1}, {"a": {"p": scored(385, in_scope=337)}})
    assert model is None and prompt is None and "No model is left" in notes[-1]


def test_scores_count_invalid_answers_as_wrong():
    questions = [Example("1", "", "yes"), Example("2", "", "no"), Example("3", "", clinc.OUT_OF_SCOPE)]
    answers = {"1": {"answer": "yes"}, "2": {"answer": "(invalid)"}, "3": {"answer": clinc.OUT_OF_SCOPE}}
    s = owned.score_prompt(answers, questions)
    assert (s["right"], s["in_scope_right"], s["out_of_scope_right"], s["invalid"]) == (2, 1, 1, 1)


def test_required_groups_come_from_the_settings():
    made = owned.groups(CONFIG, owned.prompts.load())
    assert len(made["money_and_cards"]) == 30 and made["out_of_scope"] == {clinc.OUT_OF_SCOPE}
    assert set(CONFIG["bad_model_blind_to"]) <= made["money_and_cards"]
    assert len(CONFIG["bad_model_blind_to"]) == 10


@pytest.mark.parametrize("stage", ["compare", "record", "train", "rehearse", "all"])
def test_real_gpu_stages_refuse_to_run_here(monkeypatch, stage):
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.setattr(sys, "argv", ["owned", stage, "--backup", "me/new"])
    with pytest.raises(SystemExit, match="only on Kaggle"):
        owned.main()


def test_milestone_1s_backup_is_refused(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["owned", "check", "--backup", "me/modelhandoff-results"])
    with pytest.raises(SystemExit, match="milestone 1"):
        owned.main()


def test_smoke_runs_every_step_twice_with_the_same_answers(tmp_path, monkeypatch):
    d = CONFIG["data"]
    made = clinc.split(clinc.read_file(d, ROOT / "data/raw"), d)
    monkeypatch.setattr(clinc, "split", lambda content, settings: made)  # cleaning is tested elsewhere
    saved = []
    for name in ("one", "two"):
        ctx = owned.Context(owned.smoke_config(CONFIG), tmp_path / name, ollama.Canned(lambda *_: ""), smoke=True)
        owned.smoke(ctx)
        saved.append({str(p.relative_to(ctx.results)): [(a["id"], a["answer"]) for a in json.loads(p.read_text())["answers"]]
                      for p in ctx.results.glob("answers/*/*.json")}
                     | {"rehearsal": json.loads((ctx.results / "rehearsal.json").read_text())})
    assert saved[0] == saved[1]
    assert all("SMOKE TEST" in (tmp_path / "one" / f).read_text() for f in ("comparison.md", "rehearsal.md"))
    assert saved[0]["rehearsal"]["models"]["seed 0"]["run"] == "official-more-s0"
    assert saved[0]["rehearsal"]["changed_when_trained_twice"] == 0
    splits = json.loads((tmp_path / "one/splits.json").read_text())
    assert not any(i.startswith("exam") for ids in splits["ids"].values() for i in ids)
